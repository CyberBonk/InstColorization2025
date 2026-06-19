import argparse
import os
from pathlib import Path
from types import SimpleNamespace
from typing import List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from skimage import color as skcolor
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from image_util import gen_maskrcnn_bbox_fromPred, get_box_info
from models import networks
from models.siggraph_loader import load_eccv16, load_siggraph17
from util import util


def parse_args():
    parser = argparse.ArgumentParser(description="Instance-aware colorization (modern inference)")
    parser.add_argument("input", type=str, help="Path to a grayscale image or a folder of images")
    parser.add_argument("--output", type=str, default="results", help="Output folder for colorized images")
    parser.add_argument("--base-checkpoint", type=str, default="checkpoints/base/siggraph.pth", help="SIGGRAPH generator checkpoint")
    parser.add_argument("--instance-checkpoint", type=str, default="checkpoints/instance/instance.pth", help="Instance generator checkpoint")
    parser.add_argument("--fusion-checkpoint", type=str, default="checkpoints/fusion/fusion.pth", help="Fusion generator checkpoint")
    parser.add_argument("--bbox-dir", type=str, default=None, help="Directory containing Detectron2 bbox .npz files (default: <input>_bbox)")
    parser.add_argument("--image-size", type=int, default=256, help="Resize shorter side to this for inference")
    parser.add_argument("--device", type=str, default=None, help="Device: cuda|cpu|directml. Default: auto-detect")
    parser.add_argument("--dtype", type=str, default="float32", choices=["float32", "float16"], help="Inference dtype")
    parser.add_argument("--use-bbox", action="store_true", help="Use fusion pipeline when bbox files exist")
    parser.add_argument("--max-boxes", type=int, default=8, help="Maximum number of instances to use")
    parser.add_argument("--deterministic", action="store_true", help="Enable deterministic mode")
    parser.add_argument("--run-detectron2", action="store_true", help="Attempt Detectron2 inference if bbox files are missing")
    parser.add_argument("--style", type=str, default="siggraph17", choices=["siggraph17", "eccv16"], help="Colorization style to use")
    return parser.parse_args()


def select_device(requested: Optional[str]) -> torch.device:
    if requested:
        if requested.lower() == "directml":
            try:
                import torch_directml
                return torch_directml.device()
            except Exception:
                print("DirectML requested but torch-directml is not available, falling back to CPU.")
                return torch.device("cpu")
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    try:
        import torch_directml
        return torch_directml.device()
    except Exception:
        return torch.device("cpu")


def make_opt(image_size: int) -> SimpleNamespace:
    # minimal option namespace for util/networks
    return SimpleNamespace(
        # color/lab config
        ab_norm=110.0,
        ab_max=110.0,
        ab_quant=10.0,
        l_norm=100.0,
        l_cent=50.0,
        mask_cent=0.5,
        sample_p=1.0,
        sample_Ps=[1, 2, 3, 4, 5, 6, 7, 8, 9],
        # model config
        input_nc=1,
        output_nc=2,
        ngf=64,
        norm="batch",
        no_dropout=False,
        init_type="xavier",
        which_direction="AtoB",
        classification=False,
        fineSize=image_size,
    )


def load_weights(model: torch.nn.Module, path: str, device: torch.device):
    if not Path(path).is_file():
        print(f"[warn] checkpoint not found: {path}")
        return
    state = torch.load(path, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    # handle DataParallel prefixes
    cleaned = {}
    model_state = model.state_dict()
    for k, v in state.items():
        key = k.replace("module.", "", 1) if k.startswith("module.") else k
        if key in model_state and model_state[key].shape == v.shape:
            cleaned[key] = v
    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    if missing:
        print(f"[warn] missing keys in {path}: {missing}")
    if unexpected:
        print(f"[warn] unexpected keys in {path}: {unexpected}")


def prepare_transforms(size: int):
    return transforms.Compose(
        [
            transforms.Resize((size, size), interpolation=InterpolationMode.BILINEAR),
            transforms.ToTensor(),
        ]
    )


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def find_images(root: Path) -> List[Path]:
    if root.is_file():
        return [root]
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    return [p for p in root.iterdir() if p.suffix.lower() in exts]


def to_device(t: torch.Tensor, device: torch.device, dtype: torch.dtype):
    return t.to(device=device, dtype=dtype)


def prepare_box_info(pred_bbox: np.ndarray, img_size: Tuple[int, int], final_size: int) -> Sequence[torch.Tensor]:
    box_info = []
    for scale in (1, 2, 4, 8):
        size = final_size // scale
        info = np.array([get_box_info(b, img_size, size) for b in pred_bbox])
        box_info.append(torch.from_numpy(info).long())
    return box_info


def run_siggraph(net: torch.nn.Module, img_lab: dict, opt, device, dtype):
    A = to_device(img_lab["A"], device, dtype)
    hint_B = to_device(img_lab["hint_B"], device, dtype)
    mask_B = to_device(img_lab["mask_B"], device, dtype)
    _, out_reg = net(A, hint_B, mask_B)
    return out_reg


def save_fullres_lab(orig_path: Path, ab_small: torch.Tensor, opt, out_path: Path) -> None:
    with Image.open(orig_path) as im:
        rgb_full = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    height, width = rgb_full.shape[:2]
    l_full = skcolor.rgb2lab(rgb_full)[:, :, 0]
    ab_full = F.interpolate(
        ab_small.float(), size=(height, width), mode="bicubic", align_corners=False
    )[0].detach().cpu().numpy() * opt.ab_norm
    lab = np.stack([l_full, ab_full[0], ab_full[1]], axis=2).astype(np.float32)
    rgb = np.clip(skcolor.lab2rgb(lab), 0.0, 1.0)
    Image.fromarray((rgb * 255.0).round().astype(np.uint8)).save(out_path)


def run_fusion(
    net_instance,
    net_fusion,
    full_lab: dict,
    crop_lab: dict,
    box_info_list: Sequence[torch.Tensor],
    device,
    dtype,
):
    crop_A = to_device(crop_lab["A"], device, dtype)
    crop_hint_B = to_device(crop_lab["hint_B"], device, dtype)
    crop_mask_B = to_device(crop_lab["mask_B"], device, dtype)
    _, feature_map = net_instance(crop_A, crop_hint_B, crop_mask_B)

    full_A = to_device(full_lab["A"], device, dtype)
    full_hint_B = to_device(full_lab["hint_B"], device, dtype)
    full_mask_B = to_device(full_lab["mask_B"], device, dtype)
    box_info_tensors = [b.to(device) for b in box_info_list]
    fake_B_reg = net_fusion(full_A, full_hint_B, full_mask_B, feature_map, box_info_tensors)
    return full_A, fake_B_reg


def maybe_run_detectron2(img: np.ndarray):
    try:
        import detectron2  # noqa: F401
        from detectron2 import model_zoo
        from detectron2.config import get_cfg
        from detectron2.engine import DefaultPredictor
    except Exception as e:
        print(f"[warn] Detectron2 not available: {e}")
        return None, None

    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_X_101_32x8d_FPN_3x.yaml"))
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.7
    cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url("COCO-InstanceSegmentation/mask_rcnn_X_101_32x8d_FPN_3x.yaml")
    predictor = DefaultPredictor(cfg)
    outputs = predictor(img)
    pred_bbox = outputs["instances"].pred_boxes.tensor.cpu().numpy().astype(np.int32)
    pred_scores = outputs["instances"].scores.cpu().numpy()
    return pred_bbox, pred_scores


def main():
    args = parse_args()
    device = select_device(args.device)
    dtype = torch.float16 if args.dtype == "float16" else torch.float32
    if dtype == torch.float16 and device.type == "cpu":
        print("[warn] float16 on CPU is unsupported; falling back to float32.")
        dtype = torch.float32

    if args.deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
        torch.manual_seed(0)
        np.random.seed(0)

    opt = make_opt(args.image_size)
    transform = prepare_transforms(args.image_size)

    # models
    net_siggraph = networks.SIGGRAPHGenerator(opt.input_nc + opt.output_nc + 1, opt.output_nc, norm_layer=networks.get_norm_layer(opt.norm), use_tanh=True, classification=opt.classification)
    net_siggraph.to(device=device, dtype=dtype)
    net_siggraph.eval()
    manual_path = Path(args.base_checkpoint)
    if manual_path.is_file():
        chosen_path = manual_path
    elif args.style == "siggraph17":
        chosen_path = load_siggraph17()
    else:
        chosen_path = load_eccv16()
    load_weights(net_siggraph, chosen_path, device)

    net_instance = None
    net_fusion = None
    if args.use_bbox:
        net_instance = networks.InstanceGenerator(opt.input_nc + opt.output_nc + 1, opt.output_nc, norm_layer=networks.get_norm_layer(opt.norm), use_tanh=True, classification=False)
        net_fusion = networks.FusionGenerator(opt.input_nc + opt.output_nc + 1, opt.output_nc, norm_layer=networks.get_norm_layer(opt.norm), use_tanh=True, classification=False)
        for net in (net_instance, net_fusion):
            net.to(device=device, dtype=dtype)
            net.eval()
        load_weights(net_instance, args.instance_checkpoint, device)
        load_weights(net_fusion, args.fusion_checkpoint, device)

    input_root = Path(args.input)
    images = find_images(input_root)
    if not images:
        raise SystemExit(f"No images found at {input_root}")

    out_dir = Path(args.output)
    ensure_dir(out_dir)
    bbox_dir = Path(args.bbox_dir) if args.bbox_dir else Path(f"{input_root}_bbox")

    for img_path in images:
        img = Image.open(img_path).convert("RGB")
        width, height = img.size
        full_tensor = transform(img)
        full_lab = util.get_colorization_data([full_tensor.unsqueeze(0)], opt, ab_thresh=0, p=1.0)

        use_fusion = False
        pred_bbox = None
        if args.use_bbox:
            npz_path = bbox_dir / f"{img_path.stem}.npz"
            if npz_path.is_file():
                pred_bbox = gen_maskrcnn_bbox_fromPred(npz_path, box_num_upbound=args.max_boxes)
                use_fusion = pred_bbox.shape[0] > 0
            elif args.run_detectron2:
                d2_bbox, d2_scores = maybe_run_detectron2(np.array(img)[:, :, ::-1])
                if d2_bbox is not None:
                    pred_bbox = d2_bbox
                    use_fusion = pred_bbox.shape[0] > 0
                    ensure_dir(bbox_dir)
                    np.savez(npz_path, bbox=d2_bbox, scores=d2_scores)

        if use_fusion and net_instance is not None and net_fusion is not None:
            crops = []
            for bbox in pred_bbox:
                startx, starty, endx, endy = bbox
                crops.append(transform(img.crop((startx, starty, endx, endy))))
            crop_stack = torch.stack(crops)
            crop_lab = util.get_colorization_data([crop_stack], opt, ab_thresh=0, p=1.0)
            box_info = prepare_box_info(pred_bbox, (width, height), opt.fineSize)

            with torch.inference_mode():
                full_A, fake_B = run_fusion(net_instance, net_fusion, full_lab, crop_lab, box_info, device, dtype)
                out_ab = fake_B
        else:
            with torch.inference_mode():
                out_ab = run_siggraph(net_siggraph, full_lab, opt, device, dtype)

        out_file = out_dir / f"{img_path.stem}.png"
        save_fullres_lab(img_path, out_ab, opt, out_file)
        print(f"Saved {out_file}")


if __name__ == "__main__":
    main()

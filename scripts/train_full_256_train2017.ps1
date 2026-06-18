param(
    [string]$Python = "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe",
    [int]$Epochs = 3,
    [int]$BatchSize = 16,
    [int]$Workers = 4,
    [double]$LearningRate = 0.0001,
    [string]$ExperimentName = "coco_full_256_train2017",
    [string]$SourceTrain2017 = "C:\Users\bebo\Documents\GitHub\VideoRasterization\ChromaNet_v3_complete\chromanet_v3\data\train2017",
    [string]$SeedCheckpoint = "C:\Users\bebo\Documents\GitHub\VideoRasterization\tools\AImodels\DataSets\siggraph17-df00044c.pth"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $RepoRoot

if (-not (Test-Path $Python)) {
    throw "Python not found: $Python"
}
if (-not (Test-Path $SourceTrain2017)) {
    throw "train2017 not found: $SourceTrain2017"
}
if (-not (Test-Path $SeedCheckpoint)) {
    throw "seed checkpoint not found: $SeedCheckpoint"
}

$TrainDataRoot = Join-Path $RepoRoot "train_data"
$TrainLink = Join-Path $TrainDataRoot "train2017"
New-Item -ItemType Directory -Force -Path $TrainDataRoot | Out-Null
if (-not (Test-Path $TrainLink)) {
    New-Item -ItemType Junction -Path $TrainLink -Target $SourceTrain2017 | Out-Null
}

$CheckpointDir = Join-Path $RepoRoot "checkpoints\$ExperimentName"
New-Item -ItemType Directory -Force -Path $CheckpointDir | Out-Null
$LatestCheckpoint = Join-Path $CheckpointDir "latest_net_G.pth"
if (-not (Test-Path $LatestCheckpoint)) {
    Copy-Item -LiteralPath $SeedCheckpoint -Destination $LatestCheckpoint
}

Write-Host "[start] InstColorization full branch 256 train2017"
Write-Host "[data] $TrainLink"
Write-Host "[seed] $LatestCheckpoint"
Write-Host "[config] epochs=$Epochs batch=$BatchSize workers=$Workers lr=$LearningRate"

$EndEpoch = $Epochs + 1

& $Python -u train.py `
    --stage full `
    --name $ExperimentName `
    --sample_p 1.0 `
    --epoch_count 1 `
    --niter $EndEpoch `
    --niter_decay 0 `
    --load_model `
    --lr $LearningRate `
    --model train `
    --fineSize 256 `
    --loadSize 256 `
    --batch_size $BatchSize `
    --nThreads $Workers `
    --display_id -1 `
    --no_html `
    --display_freq 100000000 `
    --print_freq 400 `
    --save_epoch_freq 1 `
    --train_img_dir "train_data/train2017" `
    2>&1 | Tee-Object -FilePath "training_full_256_train2017.log"

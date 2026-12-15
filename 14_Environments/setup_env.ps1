# 建立單一模型的獨立環境：.\14_Environments\setup_env.ps1 -Model <模型> [-TorchIndex <PyTorch 索引網址>]
# 模型：whisper / sensevoice / zipformer / wenet / wenet2
# GPU 範例：.\14_Environments\setup_env.ps1 -Model whisper -TorchIndex https://download.pytorch.org/whl/cu124
param(
    [Parameter(Mandatory = $true)][ValidateSet('whisper', 'sensevoice', 'zipformer', 'wenet', 'wenet2')][string]$Model,
    [string]$TorchIndex = '',
    [string]$Python = 'python'
)
$ErrorActionPreference = 'Stop'
$Venv = Join-Path $PSScriptRoot "..\.venvs\$Model"
& $Python -m venv $Venv
$Py = Join-Path $Venv 'Scripts\python.exe'
& $Py -m pip install --upgrade pip
if ($TorchIndex -and $Model -ne 'zipformer') {
    & $Py -m pip install torch torchaudio --index-url $TorchIndex
    if ($LASTEXITCODE -ne 0) { throw 'PyTorch install failed' }
}
& $Py -m pip install -r (Join-Path $PSScriptRoot "$Model\requirements.txt")
if ($LASTEXITCODE -ne 0) { throw 'Requirements install failed' }
& $Py (Join-Path $PSScriptRoot 'check_env.py') $Model

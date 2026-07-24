$ErrorActionPreference = "Continue"

New-Item -ItemType Directory -Force -Path "papers" | Out-Null

$papers = @(
  @{Name="02_MegaScale-MoE_2505.11432.pdf"; Url="https://arxiv.org/pdf/2505.11432"},
  @{Name="03_MegaScale-Omni_2605.08962.pdf"; Url="https://arxiv.org/pdf/2605.08962"},
  @{Name="04_HetAuto_eurosys26.pdf"; Url="https://i.cs.hku.hk/~cwu/papers/gcqi-eurosys26.pdf"},
  @{Name="05_HARP_2509.24859.pdf"; Url="https://arxiv.org/pdf/2509.24859"},
  @{Name="06_Laminar_2510.12633.pdf"; Url="https://arxiv.org/pdf/2510.12633"},
  @{Name="07_Arena_2403.16125.pdf"; Url="https://arxiv.org/pdf/2403.16125"},
  @{Name="08_FlashOverlap_2504.19519.pdf"; Url="https://arxiv.org/pdf/2504.19519"},
  @{Name="09_Picker_eurosys26.pdf"; Url="https://ipads.se.sjtu.edu.cn/_media/publications/picker-eurosys26.pdf"},
  @{Name="10_Aegis_Proactive_Change_Risk_10.1145_3767295.3803614.pdf"; Url="https://dl.acm.org/doi/pdf/10.1145/3767295.3803614"},
  @{Name="11_TAO_2510.16028.pdf"; Url="https://arxiv.org/pdf/2510.16028"},
  @{Name="12_DASH-Q_2604.13806.pdf"; Url="https://arxiv.org/pdf/2604.13806"}
)

foreach ($paper in $papers) {
  $out = Join-Path "papers" $paper.Name
  if ((Test-Path $out) -and ((Get-Item $out).Length -gt 1024)) {
    Write-Host "SKIP $($paper.Name)"
    continue
  }
  Write-Host "GET  $($paper.Name)"
  & curl.exe --ssl-no-revoke -L --fail --retry 3 --retry-delay 2 $paper.Url -o $out
  if ($LASTEXITCODE -ne 0) {
    Write-Host "FAIL $($paper.Name) from $($paper.Url)"
  }
}

Get-ChildItem papers -Filter *.pdf | Select-Object Name,Length,LastWriteTime

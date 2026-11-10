$ErrorActionPreference = 'Continue'
$os = Get-CimInstance Win32_OperatingSystem
$gpu = & nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
$dockerClient = & docker version --format '{{.Client.Version}}'
$dockerServer = & docker info --format '{{.ServerVersion}} {{.OSType}}/{{.Architecture}}; CPUs={{.NCPU}}; Memory={{.MemTotal}}; Cgroup={{.CgroupVersion}}'
$wsl = (& wsl --list --verbose) -replace "`0", ''
$distribution = & wsl -d Ubuntu -- bash -lc 'cat /etc/os-release | head -4; uname -r; df -B1 / | tail -1'
$tailscale = Get-Command tailscale -ErrorAction SilentlyContinue
$tsKnownPath = Test-Path 'C:\Program Files\Tailscale\tailscale.exe'
$disks = Get-PSDrive -PSProvider FileSystem | Where-Object Name -In C,D | Select-Object Name,Used,Free
$routes = Get-NetRoute -DestinationPrefix '0.0.0.0/0' -ErrorAction SilentlyContinue
$inventory = [ordered]@{
    observed_at_utc = (Get-Date).ToUniversalTime().ToString('o')
    host_os = "$($os.Caption) $($os.Version) $($os.OSArchitecture)"
    gpu = $gpu
    docker_client = $dockerClient
    docker_server = $dockerServer
    wsl_inventory = $wsl
    ubuntu = $distribution
    disks = $disks
    tailscale_cli_in_path = [bool]$tailscale
    tailscale_known_path_present = $tsKnownPath
    network = @{ default_route_count = @($routes).Count; route_types = @($routes | Select-Object -ExpandProperty Protocol -Unique); private_addresses = 'redacted'; wan_path = 'not measured; guest deferred'; bandwidth = 'not measured' }
    guest = @{ accessible = $false; status = 'owner arranging; inventory pending' }
    initial_state = 'Docker Desktop and both WSL distros stopped; Docker Desktop started for pilot'
    gpu_container_support = 'see image-smoke.json for real CUDA forward/backward result'
}
$inventory | ConvertTo-Json -Depth 6 | Set-Content -Encoding utf8 evidence\inventory.json

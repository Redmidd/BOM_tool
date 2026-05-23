$ErrorActionPreference = "Stop"

# 小团队局域网使用启动脚本。
# 如需访问密码，取消下一行注释并改成自己的密码。
# $env:PARTS_APP_PASSWORD = "123456"

$port = 8502
$hostAddress = "0.0.0.0"
$ipAddresses = Get-NetIPAddress -AddressFamily IPv4 |
    Where-Object {
        $_.IPAddress -notlike "127.*" -and
        $_.IPAddress -notlike "169.254.*" -and
        $_.PrefixOrigin -ne "WellKnown"
    } |
    Sort-Object InterfaceAlias, IPAddress |
    Select-Object -ExpandProperty IPAddress -Unique

Write-Host "Starting Parts Recognition Tool..."
Write-Host "Local:   http://localhost:$port"
if ($ipAddresses.Count -gt 0) {
    Write-Host "LAN URLs:"
    foreach ($ip in $ipAddresses) {
        Write-Host "  http://$ip`:$port"
    }
} else {
    Write-Host "LAN:     No LAN IPv4 address found. Check network connection."
}
Write-Host ""

python -m streamlit run app.py --server.address $hostAddress --server.port $port --server.headless true --browser.gatherUsageStats false

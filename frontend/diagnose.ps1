# 前端空白页面诊断脚本
Write-Host "=== LLM 安全评测系统 - 前端诊断 ===" -ForegroundColor Cyan
Write-Host ""

# 检查 Node.js
Write-Host "检查 Node.js..." -ForegroundColor Yellow
$nodeVersion = node --version 2>$null
if ($LASTEXITCODE -eq 0) {
    Write-Host "✓ Node.js 版本: $nodeVersion" -ForegroundColor Green
} else {
    Write-Host "✗ Node.js 未安装" -ForegroundColor Red
    exit 1
}

# 检查 npm
Write-Host ""
Write-Host "检查 npm..." -ForegroundColor Yellow
$npmVersion = npm --version 2>$null
if ($LASTEXITCODE -eq 0) {
    Write-Host "✓ npm 版本: $npmVersion" -ForegroundColor Green
} else {
    Write-Host "✗ npm 未安装" -ForegroundColor Red
    exit 1
}

# 检查 node_modules
Write-Host ""
Write-Host "检查 node_modules..." -ForegroundColor Yellow
if (Test-Path "node_modules") {
    $moduleCount = (Get-ChildItem node_modules -Directory).Count
    Write-Host "✓ node_modules 存在 ($moduleCount 个包)" -ForegroundColor Green
} else {
    Write-Host "✗ node_modules 不存在，需要运行 npm install" -ForegroundColor Red
}

# 检查关键文件
Write-Host ""
Write-Host "检查关键文件..." -ForegroundColor Yellow
$files = @(
    "index.html",
    "vite.config.ts",
    "postcss.config.js",
    "tailwind.config.js",
    "src/main.tsx",
    "src/App.tsx"
)

foreach ($file in $files) {
    if (Test-Path $file) {
        Write-Host "  ✓ $file" -ForegroundColor Green
    } else {
        Write-Host "  ✗ $file 缺失" -ForegroundColor Red
    }
}

# 检查端口
Write-Host ""
Write-Host "检查端口 3000..." -ForegroundColor Yellow
$portInUse = Get-NetTCPConnection -LocalPort 3000 -ErrorAction SilentlyContinue
if ($portInUse) {
    Write-Host "⚠ 端口 3000 已被占用" -ForegroundColor Yellow
} else {
    Write-Host "✓ 端口 3000 可用" -ForegroundColor Green
}

Write-Host ""
Write-Host "=== 诊断完成 ===" -ForegroundColor Cyan
Write-Host ""
Write-Host "建议操作：" -ForegroundColor White
Write-Host "1. 如果 node_modules 不存在，运行: npm install" -ForegroundColor Gray
Write-Host "2. 启动开发服务器: npm run dev" -ForegroundColor Gray
Write-Host "3. 在浏览器中按 F12 查看控制台错误" -ForegroundColor Gray
Write-Host ""
Read-Host "按回车键退出"

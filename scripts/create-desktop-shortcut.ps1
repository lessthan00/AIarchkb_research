# Create a custom Windows .ico icon and a Desktop shortcut for AI Arch KB
param(
    [string]$ShortcutName = "AI Arch KB"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$AssetsDir = Join-Path $RepoRoot "assets"
$IconPath = Join-Path $AssetsDir "ai_arch_kb.ico"
$LauncherScript = Join-Path $PSScriptRoot "desktop.ps1"

New-Item -ItemType Directory -Force -Path $AssetsDir | Out-Null

# 1. Generate a crisp 64x64 PNG-embedded .ico using built-in .NET System.Drawing
Add-Type -AssemblyName System.Drawing
$size = 64
$bmp = New-Object System.Drawing.Bitmap($size, $size)
$g = [System.Drawing.Graphics]::FromImage($bmp)
$g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
$g.TextRenderingHint = [System.Drawing.Text.TextRenderingHint]::AntiAliasGridFit

# Background gradient rounded square
$bgRect = New-Object System.Drawing.Rectangle(2, 2, 60, 60)
$bgBrush = New-Object System.Drawing.Drawing2D.LinearGradientBrush(
    $bgRect,
    [System.Drawing.Color]::FromArgb(255, 15, 23, 42),
    [System.Drawing.Color]::FromArgb(255, 30, 58, 138),
    45.0
)
$path = New-Object System.Drawing.Drawing2D.GraphicsPath
$radius = 14
$path.AddArc(2, 2, $radius, $radius, 180, 90)
$path.AddArc(62 - $radius, 2, $radius, $radius, 270, 90)
$path.AddArc(62 - $radius, 62 - $radius, $radius, $radius, 0, 90)
$path.AddArc(2, 62 - $radius, $radius, $radius, 90, 90)
$path.CloseFigure()
$g.FillPath($bgBrush, $path)

# Accent border
$borderPen = New-Object System.Drawing.Pen([System.Drawing.Color]::FromArgb(255, 56, 189, 248), 2.5)
$g.DrawPath($borderPen, $path)

# "KB" bold emblem + emerald accent bar
$font = New-Object System.Drawing.Font("Segoe UI", 22, [System.Drawing.FontStyle]::Bold)
$textBrush = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(255, 248, 250, 252))
$sf = New-Object System.Drawing.StringFormat
$sf.Alignment = [System.Drawing.StringAlignment]::Center
$sf.LineAlignment = [System.Drawing.StringAlignment]::Center
$g.DrawString("KB", $font, $textBrush, (New-Object System.Drawing.RectangleF(0, 2, 64, 48)), $sf)

$accentBrush = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(255, 52, 211, 153))
$g.FillRectangle($accentBrush, 16, 49, 32, 4)

# Save bitmap as PNG bytes and wrap in valid ICO container
$pngStream = New-Object System.IO.MemoryStream
$bmp.Save($pngStream, [System.Drawing.Imaging.ImageFormat]::Png)
$pngBytes = $pngStream.ToArray()

$icoStream = New-Object System.IO.MemoryStream
$writer = New-Object System.IO.BinaryWriter($icoStream)
# ICONDIR header (6 bytes)
$writer.Write([UInt16]0)   # Reserved
$writer.Write([UInt16]1)   # Type: 1 = ICO
$writer.Write([UInt16]1)   # Count: 1 image
# ICONDIRENTRY (16 bytes)
$writer.Write([Byte]$size) # Width
$writer.Write([Byte]$size) # Height
$writer.Write([Byte]0)     # ColorCount
$writer.Write([Byte]0)     # Reserved
$writer.Write([UInt16]1)   # Planes
$writer.Write([UInt16]32)  # BitCount
$writer.Write([UInt32]$pngBytes.Length) # BytesInRes
$writer.Write([UInt32]22)  # ImageOffset (6 + 16)
$writer.Write($pngBytes)
$writer.Flush()

[System.IO.File]::WriteAllBytes($IconPath, $icoStream.ToArray())

$writer.Dispose()
$icoStream.Dispose()
$pngStream.Dispose()
$g.Dispose()
$bmp.Dispose()

# 2. Create Windows Desktop shortcut (.lnk)
$DesktopDir = [Environment]::GetFolderPath("Desktop")
$ShortcutPath = Join-Path $DesktopDir "$ShortcutName.lnk"

$WshShell = New-Object -ComObject WScript.Shell
$Shortcut = $WshShell.CreateShortcut($ShortcutPath)
$Shortcut.TargetPath = "powershell.exe"
$Shortcut.Arguments = "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$LauncherScript`""
$Shortcut.WorkingDirectory = $RepoRoot
$Shortcut.IconLocation = "$IconPath,0"
$Shortcut.Description = "AI Arch KB - 个人 AI 架构科研知识库与实验系统"
$Shortcut.Save()

Write-Host "Icon generated: $IconPath" -ForegroundColor Green
Write-Host "Desktop shortcut created: $ShortcutPath" -ForegroundColor Green

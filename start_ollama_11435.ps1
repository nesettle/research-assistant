$env:OLLAMA_HOST = "0.0.0.0:11435"
$env:OLLAMA_VULKAN = "1"

Start-Process `
    -FilePath "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" `
    -ArgumentList "serve" `
    -WindowStyle Hidden

Write-Host "Ollama started on http://localhost:11435"

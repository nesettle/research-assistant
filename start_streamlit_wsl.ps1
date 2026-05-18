$ProjectDir = "/mnt/c/Users/lbwnb/research-assistant"
$VenvActivate = "~/.venvs/research-assistant/bin/activate"
$OllamaUrl = "http://172.17.16.1:11435"
$LogPath = "/tmp/research-assistant-streamlit.log"

$Command = @"
cd $ProjectDir
source $VenvActivate
export OLLAMA_BASE_URL=$OllamaUrl
export LIGHTRAG_API_BASE=$OllamaUrl/v1
streamlit run app.py --server.address 0.0.0.0 --server.port 8502 --server.headless true --browser.gatherUsageStats false > $LogPath 2>&1
"@

wsl -e bash -lc $Command

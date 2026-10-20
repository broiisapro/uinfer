# Renders the uinfer chat demo. Place the `uinfer` binary on PATH and run
# `vhs demo/chat.tape` from the repository root.
Output demo/chat.gif

Set FontSize 20
Set Width 1200
Set Height 720
Set Padding 20
Set BorderRadius 8
Set Theme "Catppuccin Mocha"
Set Shell "bash"

Type "uinfer chat --model $HOME/.cache/uinfer-models/Qwen2.5-0.5B-Instruct --quant int8"
Enter
Sleep 2s

Type "What is the capital of Canada?"
Enter
Sleep 15s

Type "/exit"
Enter
Sleep 1s

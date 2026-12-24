# Records demo/chat.gif: a real chat with the int8 model, summary lines included.
# Run it from the repository root, after the release build and
# scripts/fetch_model.sh:
#
#   vhs demo/chat.tape
Output demo/chat.gif

Set Shell "bash"
Set FontSize 20
Set Width 1200
Set Height 640
Set Padding 20
Set Framerate 24
Set TypingSpeed 40ms
Set Theme "Catppuccin Mocha"

Type "./build/release/bin/uinfer chat --model models/Qwen2.5-0.5B-Instruct --quant int8"
Enter
# The chat shows "> " when it is ready for the next message.
Wait+Line@60s /^>\s*$/
Sleep 1s

Type "Explain in two sentences what a hash table is."
Enter
Wait+Line@60s /^>\s*$/
Sleep 2s

Type "Write a four-line poem about the sea at night."
Enter
Wait+Line@60s /^>\s*$/
Sleep 4s

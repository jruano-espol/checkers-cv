# Checkers CV

Real time checkers validator with computer vision. Play checkers on real life,
while the computer validates every movement from each player.
On the left the captured camera footage is shown, and on the right the computer vision
interpretation of all of the pieces in the board is shown.

> [!WARNING]
> This is an academic project, and it is for now UNFINISHED.

# Usage

- First install "IP Webcam" on your smartphone.
- Once you got it installed click on "Start server".
- If the url of the IP is different change the source code of the app (the URL constant) to match it.

The program still works fine if it's not yet connected to the server, but it keeps retrying to connect.
Once it connects with the server it is able to display the video on the window.
It is also fine if the connection dies during the program's execution.

On unix platforms:
```bash
python3 src/main.py
```

On windows:
```bash
py src\main.py
```

Now point the camera to a checkers board with a top-down view.
Follow the instructions of the program to know which player's turn it is,
and also to know if your move was valid (if it isn't you must return the board to the previous state).

"""``anybatch run``: a model in the terminal, without a server.

A line of the console and the arguments of a command take the same way::

    inputs.py    text, paths, folders  -> Item
    session.py   Item                  -> engine -> Result
    view.py      Result                -> what the terminal shows
    files.py     Result                -> JSONL, text, or a picture with boxes
    screen.py    spinners and progress bars around all that
    shell.py     the prompt, its commands and completion
"""

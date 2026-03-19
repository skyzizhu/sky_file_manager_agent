Folder CLI demo

This project shows how to turn a Python script like `./folder_cli.py` into a real terminal command named `folder`.

Install locally on macOS:

```bash
cd /Users/skyzizhu/Desktop/shuguan
python3 -m pip install -e . --user
```

If `folder` is not found afterward, add the user script directory to your shell path:

```bash
echo 'export PATH="$HOME/Library/Python/3.9/bin:$PATH"' >> ~/.bash_profile
source ~/.bash_profile
```

Examples:

```bash
folder --base ~/Desktop list
folder --base ~/Desktop create demo-folder
folder --base ~/Desktop show demo-folder
folder --base ~/Desktop rename demo-folder demo-app
folder --base ~/Desktop delete demo-app
folder --base ~/Desktop delete demo-app --force
```

How it becomes `folder`:

1. `pyproject.toml` declares a script entry:
   `folder = "folder_cli.cli:main"`
2. `pip install -e . --user` creates an executable command named `folder`
3. That command runs the `main()` function in `folder_cli/cli.py`

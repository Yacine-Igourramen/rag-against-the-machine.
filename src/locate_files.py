import os

j = 10
a = 15


def list_files():
    root = "data/raw/vllm-0.10.1"

    python_files = []
    markdown_files = []

    for current_dir, dirs, files in os.walk(root):

        for filename in files:
            path = os.path.join(current_dir, filename)

            if filename.endswith(".py"):
                python_files.append(path)

            elif filename.endswith((".md",".txt")) :
                markdown_files.append(path)

    return python_files, markdown_files

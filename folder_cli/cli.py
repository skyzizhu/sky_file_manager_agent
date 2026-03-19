import argparse
from folder_core.operations import (
    create_folder,
    delete_folder,
    list_folders,
    rename_folder,
    resolve_base,
    show_folder,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Folder CRUD CLI")
    parser.add_argument(
        "--base",
        default=".",
        help="Base directory to operate in. Defaults to the current directory.",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    create_parser = subparsers.add_parser("create", help="Create a folder")
    create_parser.add_argument("name", help="Folder name")

    subparsers.add_parser("list", help="List folders")

    show_parser = subparsers.add_parser("show", help="Show folder info")
    show_parser.add_argument("name", help="Folder name")

    rename_parser = subparsers.add_parser("rename", help="Rename a folder")
    rename_parser.add_argument("old_name", help="Current folder name")
    rename_parser.add_argument("new_name", help="New folder name")

    delete_parser = subparsers.add_parser("delete", help="Move a folder to the agent trash")
    delete_parser.add_argument("name", help="Folder name")
    delete_parser.add_argument(
        "--force",
        action="store_true",
        help="Compatibility flag. Delete now moves folders to trash even when they are not empty.",
    )

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    base = resolve_base(args.base)

    if args.command == "create":
        result = create_folder(base, args.name)
        print(result.message)
    elif args.command == "list":
        result = list_folders(base)
        if result.folders:
            for folder in result.folders:
                print(folder)
        else:
            print(result.message)
    elif args.command == "show":
        result = show_folder(base, args.name)
        if not result.success:
            print(result.message)
            return

        print(f"Name: {args.name}")
        print(f"Path: {result.path}")
        print(f"Items: {result.items}")
    elif args.command == "rename":
        result = rename_folder(base, args.old_name, args.new_name)
        print(result.message)
    elif args.command == "delete":
        result = delete_folder(base, args.name, args.force)
        print(result.message)


if __name__ == "__main__":
    main()

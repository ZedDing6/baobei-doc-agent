import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path)
    parser.add_argument("question")
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.file.is_file():
        parser.error(f"文件不存在 {args.file}")
    if args.output and args.output.resolve() == args.file.resolve():
        parser.error("输出路径不能覆盖输入文档")
    from document_agent.service import ask_document
    try:
        result = ask_document(args.file, args.question, args.models)
    except ValueError as error:
        parser.error(str(error))
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()

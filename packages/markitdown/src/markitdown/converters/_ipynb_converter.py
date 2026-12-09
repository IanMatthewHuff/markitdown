from typing import BinaryIO, Any
import json

from .._base_converter import DocumentConverter, DocumentConverterResult
from .._exceptions import FileConversionException
from .._stream_info import StreamInfo

CANDIDATE_MIME_TYPE_PREFIXES = [
    "application/json",
]

ACCEPTED_FILE_EXTENSIONS = [".ipynb"]


class IpynbConverter(DocumentConverter):
    """Converts Jupyter Notebook (.ipynb) files to Markdown."""

    def accepts(
        self,
        file_stream: BinaryIO,
        stream_info: StreamInfo,
        **kwargs: Any,  # Options to pass to the converter
    ) -> bool:
        mimetype = (stream_info.mimetype or "").lower()
        extension = (stream_info.extension or "").lower()

        if extension in ACCEPTED_FILE_EXTENSIONS:
            return True

        for prefix in CANDIDATE_MIME_TYPE_PREFIXES:
            if mimetype.startswith(prefix):
                # Read further to see if it's a notebook
                cur_pos = file_stream.tell()
                try:
                    encoding = stream_info.charset or "utf-8"
                    notebook_content = file_stream.read().decode(encoding)
                    return (
                        "nbformat" in notebook_content
                        and "nbformat_minor" in notebook_content
                    )
                except (ValueError, LookupError):
                    return False
                finally:
                    file_stream.seek(cur_pos)

        return False

    def convert(
        self,
        file_stream: BinaryIO,
        stream_info: StreamInfo,
        **kwargs: Any,  # Options to pass to the converter
    ) -> DocumentConverterResult:
        # Parse and convert the notebook
        encoding = stream_info.charset or "utf-8"
        notebook_content = file_stream.read().decode(encoding=encoding)

        # Editors and Windows tooling prepend a UTF-8 BOM, which json rejects
        # outright; strip it so the notebook is read as a notebook.
        notebook_content = notebook_content.lstrip("\ufeff")

        return self._convert(
            json.loads(notebook_content),
            include_outputs=kwargs.get("include_outputs", False),
        )

    def _convert(
        self, notebook_content: dict, include_outputs: bool = False
    ) -> DocumentConverterResult:
        """Helper function that converts notebook JSON content to Markdown."""
        try:
            md_output = []
            title = None

            for cell in notebook_content.get("cells", []):
                cell_type = cell.get("cell_type", "")
                source_lines = cell.get("source", [])

                if cell_type == "markdown":
                    md_output.append("".join(source_lines))

                    # Extract the first # heading as title if not already found
                    if title is None:
                        for line in source_lines:
                            if line.startswith("# "):
                                title = line.removeprefix("# ").strip()
                                break

                elif cell_type == "code":
                    # Code cells are wrapped in Markdown code blocks
                    md_output.append(f"```python\n{''.join(source_lines)}\n```")

                    if include_outputs:
                        for output in cell.get("outputs", []):
                            output_markdown = self._convert_output(output)
                            if output_markdown:
                                md_output.append(output_markdown)
                elif cell_type == "raw":
                    md_output.append(f"```\n{''.join(source_lines)}\n```")

            md_text = "\n\n".join(md_output)

            # Check for title in notebook metadata
            title = notebook_content.get("metadata", {}).get("title", title)

            return DocumentConverterResult(
                markdown=md_text,
                title=title,
            )

        except Exception as e:
            raise FileConversionException(
                f"Error converting .ipynb file: {str(e)}"
            ) from e

    @staticmethod
    def _convert_output(output: dict[str, Any]) -> str:
        """Convert a notebook code cell output to Markdown."""
        output_type = output.get("output_type")

        if output_type == "stream":
            text = IpynbConverter._join_output_text(output.get("text", []))
            return IpynbConverter._fenced_text(text) if text else ""

        if output_type == "error":
            traceback = output.get("traceback", [])
            text = (
                IpynbConverter._join_output_text(traceback)
                if traceback
                else f"{output.get('ename', 'Error')}: {output.get('evalue', '')}"
            )
            return IpynbConverter._fenced_text(text)

        data = output.get("data", {})
        if not isinstance(data, dict):
            return ""

        if "text/markdown" in data:
            return IpynbConverter._join_output_text(data["text/markdown"]).strip()

        if "text/html" in data:
            html = IpynbConverter._join_output_text(data["text/html"])
            from ._html_converter import HtmlConverter

            markdown = HtmlConverter().convert_string(html).markdown.strip()
            if markdown:
                return markdown

        if "text/plain" in data:
            text = IpynbConverter._join_output_text(data["text/plain"])
            return IpynbConverter._fenced_text(text) if text else ""

        return ""

    @staticmethod
    def _join_output_text(value: Any) -> str:
        """Join notebook's string-or-list representation for text MIME bundles."""
        if isinstance(value, list):
            return "".join(str(part) for part in value)
        return str(value) if value is not None else ""

    @staticmethod
    def _fenced_text(text: str) -> str:
        """Fence plain text with a delimiter long enough not to occur in its body."""
        fence = "```"
        while fence in text:
            fence += "`"
        return f"{fence}text\n{text.rstrip()}\n{fence}"

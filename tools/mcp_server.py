"""Custom RAG MCP server for codebase retrieval in Continue (MCP v2)"""

import os
import sys
import lancedb
import asyncio
from mcp.server.mcpserver import MCPServer
from embeddings import get_embedding_func

# for execute script tool
import shlex
import signal
from pathlib import Path
from typing import Optional



def log_debug(msg: str):
    print(f"[DEBUG mcp_server] {msg}", file=sys.stderr, flush=True)

log_debug("Script execution started.")

# 1. Database Setup
try:
    DB_PATH = os.getenv("LANCEDB_PATH", "./lancedb_index")
    db = lancedb.connect(DB_PATH)
    
    # LanceDB v2 fix: list_tables() replaces table_names()
    existing_tables = db.list_tables() if hasattr(db, "list_tables") else db.table_names()
    
    # LanceDB >=0.38 returns ListTablesResponse (has .tables); older versions return list[str]
    if hasattr(existing_tables, "tables"):
        existing_tables = existing_tables.tables

    if "code_index" in existing_tables:
        table = db.open_table("code_index")
    else:
        table = None
        log_debug("WARNING: Table 'code_index' does not exist yet.")
except Exception as e:
    log_debug(f"FATAL ERROR during DB setup: {e}")
    sys.exit(1)

# 2. Instantiate MCP Server
mcp = MCPServer("custom-rag-server")

@mcp.tool()
async def search_codebase(query: str, limit: int = 5) -> str:
    """Search the indexed codebase using vector similarity.

    Embeds the provided natural-language ``query`` with the configured
    OpenRouter embedding function and returns the top ``limit`` most
    similar code chunks from the LanceDB ``code_index`` table.

    Args:
        query: Natural-language or code query string to search for.
        limit: Maximum number of matching chunks to return. Defaults to 5.

    Returns:
        A newline-separated string where each result is formatted as::

            --- File: <filepath> (Lines <start_line>-<end_line>) ---
            <chunk text>

        If the code index table has not been initialized, or if the
        underlying search raises an exception, an error message string
        is returned instead of raising.
    """
    if table is None:
        return "Error: Code index table is not initialized."

    try:
        func = get_embedding_func()  # must run before table.search so registry var is set
        results = table.search(query).limit(limit).to_list()
        formatted = [
            f"--- File: {r['filepath']} (Lines {r['start_line']}-{r['end_line']}) ---\n{r['text']}"
            for r in results
        ]
        return "\n\n".join(formatted)
    except Exception as e:
        log_debug(f"search_codebase failed: {type(e).__name__}: {e}")
        return f"Error executing search: {type(e).__name__}: {e}"


@mcp.tool()
async def get_file_context(filepath: str) -> str:
    """Retrieve every indexed chunk that belongs to a specific file.

    Looks up all rows in the ``code_index`` table whose ``filepath``
    column exactly matches the provided path, sorts them by their
    starting line number, and concatenates their raw text. This is
    useful for reconstructing the full indexed contents of a file so
    that additional context can be provided to a downstream model.

    Args:
        filepath: Path of the file (as stored at indexing time) whose
            chunks should be retrieved.

    Returns:
        A string beginning with a ``=== File Context: <filepath> ===``
        header followed by each chunk separated by blank lines. If no
        chunks are found for the file, a "No indexed chunks found"
        message is returned. If the code index table is unavailable or
        the lookup raises, an error message string is returned.
    """
    if table is None:
        return "Error: Code index table is not initialized."

    try:
        func = get_embedding_func()
        safe_path = filepath.replace("'", "''")
        results = (
            table.search()
            .where(f"filepath = '{safe_path}'")
            .limit(10000)
            .to_list()
        )
        if not results:
            return f"No indexed chunks found for file: {filepath}"

        # Merge overlapping chunks by absolute line number.
        line_map: dict[int, str] = {}
        for r in sorted(results, key=lambda x: x["start_line"]):
            start = r["start_line"]
            for offset, line in enumerate(r["text"].splitlines()):
                line_map.setdefault(start + offset, line)

        if not line_map:
            return f"No indexed chunks found for file: {filepath}"

        ordered = [line_map[n] for n in sorted(line_map)]
        return (
            f"=== File Context: {filepath} ===\n\n" + "\n".join(ordered)
        )
    except Exception as e:
        log_debug(f"get_file_context failed: {type(e).__name__}: {e}")
        return f"Error retrieving file context: {type(e).__name__}: {e}"
    

@mcp.tool()
async def run_script(
    filepath: str,
    args: str = "",
    interpreter: Optional[str] = None,
    timeout: int = 60,
    cwd: Optional[str] = None,
) -> str:
    """Execute a script file present in the workspace and return its output.

    Resolves ``filepath`` relative to the workspace root (or absolute if it
    already is), determines an interpreter to run it with (either the
    explicit ``interpreter`` argument or one inferred from the file
    extension), executes it as a subprocess, and captures stdout, stderr,
    and the exit code.

    Supported extensions when auto-detecting an interpreter:

    * ``.py``   -> ``python3``
    * ``.sh``   -> ``bash``
    * ``.bash`` -> ``bash``
    * ``.js``   -> ``node``
    * ``.mjs``  -> ``node``
    * ``.ts``   -> ``npx ts-node`` (fallback: ``ts-node``)
    * ``.rb``   -> ``ruby``
    * ``.pl``   -> ``perl``
    * ``.php``  -> ``php``
    * ``.go``   -> executed via ``go run``
    * Anything else with the executable bit set is run directly.

    Args:
        filepath: Path of the script to run, relative to the workspace
            root (or absolute).
        args: Optional string of CLI arguments passed to the script.
            Parsed with ``shlex.split`` so quoting works as expected.
        interpreter: Optional explicit interpreter command (e.g.
            ``"python3"``) to use instead of auto-detecting one.
        timeout: Seconds to allow the script to run before killing it.
            Defaults to 60.
        cwd: Optional working directory for the subprocess. Defaults to
            the script's parent directory.

    Returns:
        A formatted string containing the command that was executed, the
        captured stdout, the captured stderr, the exit code, and any
        timeout/error information.
    """
    try:
        script_path = Path(filepath)
        if not script_path.is_absolute():
            script_path = (WORKSPACE_ROOT / script_path).resolve()

        if not script_path.exists():
            return f"Error: script not found: {script_path}"
        if not script_path.is_file():
            return f"Error: not a file: {script_path}"

        try:
            extra_args = shlex.split(args) if args else []
        except ValueError as e:
            return f"Error parsing args: {e}"

        # Determine the command to execute.
        if interpreter:
            try:
                interp_parts = shlex.split(interpreter)
            except ValueError as e:
                return f"Error parsing interpreter: {e}"
            cmd = [*interp_parts, str(script_path), *extra_args]
        else:
            ext = script_path.suffix.lower()
            if ext == ".py":
                cmd = ["python3", str(script_path), *extra_args]
            elif ext in (".sh", ".bash"):
                cmd = ["bash", str(script_path), *extra_args]
            elif ext in (".js", ".mjs", ".cjs"):
                cmd = ["node", str(script_path), *extra_args]
            elif ext == ".ts":
                cmd = ["npx", "ts-node", str(script_path), *extra_args]
            elif ext == ".rb":
                cmd = ["ruby", str(script_path), *extra_args]
            elif ext == ".pl":
                cmd = ["perl", str(script_path), *extra_args]
            elif ext == ".php":
                cmd = ["php", str(script_path), *extra_args]
            elif ext == ".go":
                cmd = ["go", "run", str(script_path), *extra_args]
            elif os.access(script_path, os.X_OK):
                cmd = [str(script_path), *extra_args]
            else:
                return (
                    f"Error: cannot determine interpreter for '{script_path}'. "
                    "Pass an explicit 'interpreter' argument."
                )

        work_dir = Path(cwd).resolve() if cwd else script_path.parent

        log_debug(f"run_script executing: {cmd} (cwd={work_dir})")

        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=str(work_dir),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except FileNotFoundError as e:
            return f"Error: interpreter not found ({cmd[0]}): {e}"

        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(), timeout=timeout
            )
            timed_out = False
        except asyncio.TimeoutError:
            timed_out = True
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            stdout_b, stderr_b = await proc.communicate()

        stdout = stdout_b.decode("utf-8", errors="replace") if stdout_b else ""
        stderr = stderr_b.decode("utf-8", errors="replace") if stderr_b else ""

        parts = [
            f"$ {' '.join(shlex.quote(c) for c in cmd)}",
            f"(cwd: {work_dir})",
            "",
            "--- stdout ---",
            stdout.rstrip("\n") if stdout else "(empty)",
            "",
            "--- stderr ---",
            stderr.rstrip("\n") if stderr else "(empty)",
            "",
        ]
        if timed_out:
            parts.append(f"*** TIMEOUT after {timeout}s (process killed) ***")
        parts.append(f"Exit code: {proc.returncode}")
        return "\n".join(parts)

    except Exception as e:
        log_debug(f"run_script failed: {type(e).__name__}: {e}")
        return f"Error running script: {type(e).__name__}: {e}"


if __name__ == "__main__":
    log_debug("Starting MCPServer stdio loop...")
    
    # FastMCP/MCPServer run handles stdio by default when passed transport or run as async
    try:
        # If using MCPServer / FastMCP v2 interface
        if hasattr(mcp, "run_stdio_async"):
            asyncio.run(mcp.run_stdio_async())
        else:
            # Standard async runner for mcp.run()
            asyncio.run(mcp.run())
    except KeyboardInterrupt:
        log_debug("Server stopped by user.")
    except Exception as e:
        log_debug(f"Server crashed: {e}")



import logging
import os
import re
import time
import base64
import httpx
from fastapi import HTTPException
from backend.config.settings import settings
from backend.utils.file_paths import allocate_workspace_upload_path, sanitize_filename

USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
logger = logging.getLogger(__name__)

from urllib.parse import quote, urlparse


def parse_github_repo(url: str) -> tuple[str, str]:
    """Parses owner and repo name strictly from github.com URLs."""
    try:
        parsed = urlparse((url or "").strip())
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid GitHub URL. Format: https://github.com/owner/repository")
    host = (parsed.hostname or "").lower()
    if parsed.scheme.lower() not in ("http", "https") or host not in ("github.com", "www.github.com"):
        raise HTTPException(status_code=400, detail="Invalid GitHub URL. Format: https://github.com/owner/repository")
    parts = [p for p in (parsed.path or "").split("/") if p]
    if len(parts) < 2:
        raise HTTPException(status_code=400, detail="Invalid GitHub URL. Format: https://github.com/owner/repository")
    owner = parts[0]
    repo = parts[1].removesuffix(".git")
    if (
        owner in (".", "..")
        or repo in (".", "..", "")
        or not re.fullmatch(r"[a-zA-Z0-9_\-\.]+", owner)
        or not re.fullmatch(r"[a-zA-Z0-9_\-\.]+", repo)
    ):
        raise HTTPException(status_code=400, detail="Invalid GitHub URL. Format: https://github.com/owner/repository")
    return owner, repo

async def extract_github_repo_docs(url: str, workspace_id: int | None = None) -> tuple[str, str]:
    """
    Ingests a public GitHub repository by extracting its metadata, README,
    file structure tree, and core documentation files into a consolidated Markdown document.
    Returns: (clean_filename, file_path)
    """
    owner, repo = parse_github_repo(url)
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "application/vnd.github.v3+json"
    }

    async with httpx.AsyncClient(timeout=15.0) as client:
        # 1. Fetch Repository Metadata
        repo_api_url = f"https://api.github.com/repos/{owner}/{repo}"
        try:
            repo_resp = await client.get(repo_api_url, headers=headers)
            if repo_resp.status_code == 404:
                raise HTTPException(status_code=404, detail=f"GitHub repository '{owner}/{repo}' not found or is private.")
            elif repo_resp.status_code == 403 and "rate limit" in repo_resp.text.lower():
                raise HTTPException(status_code=429, detail="GitHub API rate limit exceeded. Please try again later.")
            elif repo_resp.status_code >= 400:
                raise HTTPException(status_code=400, detail=f"GitHub API error: HTTP {repo_resp.status_code}")
            
            repo_info = repo_resp.json()
        except HTTPException:
            raise
        except Exception as e:
            logger.warning("Failed to connect to GitHub for %s/%s: %s", owner, repo, e)
            raise HTTPException(status_code=400, detail="Failed to connect to GitHub.")

        description = repo_info.get("description") or "No description provided."
        stars = repo_info.get("stargazers_count", 0)
        forks = repo_info.get("forks_count", 0)
        language = repo_info.get("language") or "Unspecified"
        default_branch = repo_info.get("default_branch") or "main"
        topics = repo_info.get("topics") or []

        # 2. Fetch README.md
        readme_content = ""
        try:
            readme_url = f"https://api.github.com/repos/{owner}/{repo}/readme"
            readme_resp = await client.get(readme_url, headers=headers)
            if readme_resp.status_code == 200:
                readme_data = readme_resp.json()
                encoded_content = readme_data.get("content", "")
                readme_content = base64.b64decode(encoded_content).decode('utf-8', errors='ignore')
        except Exception:
            readme_content = "README could not be fetched."

        # 3. Fetch Repository Tree
        tree_summary = []
        doc_files_to_fetch = []
        try:
            tree_url = f"https://api.github.com/repos/{owner}/{repo}/git/trees/{default_branch}?recursive=1"
            tree_resp = await client.get(tree_url, headers=headers)
            if tree_resp.status_code == 200:
                tree_data = tree_resp.json().get("tree", [])
                for item in tree_data:
                    path = item.get("path", "")
                    if item.get("type") == "blob":
                        # Record relevant files in tree summary
                        lower_p = path.lower()
                        if lower_p.endswith(('.md', '.py', '.js', '.ts', '.go', '.rs', '.json', '.yaml', '.yml', '.toml')):
                            tree_summary.append(path)
                        # Identify documentation markdown files
                        if lower_p.endswith('.md') and not lower_p.startswith('readme') and len(doc_files_to_fetch) < 4:
                            doc_files_to_fetch.append(path)
        except Exception:
            pass

        # 4. Fetch additional doc files with bounded streaming read
        extra_docs = []
        for doc_path in doc_files_to_fetch:
            try:
                quoted_branch = quote(default_branch, safe="")
                quoted_path = quote(doc_path, safe="/")
                raw_doc_url = f"https://raw.githubusercontent.com/{owner}/{repo}/{quoted_branch}/{quoted_path}"
                async with client.stream("GET", raw_doc_url, headers=headers) as raw_resp:
                    if raw_resp.status_code == 200:
                        buf = bytearray()
                        async for chunk in raw_resp.aiter_bytes():
                            buf.extend(chunk)
                            if len(buf) >= 20000:
                                break
                        text_snippet = buf.decode("utf-8", errors="replace")[:10000]
                        extra_docs.append(f"### Documentation: `{doc_path}`\n\n{text_snippet}\n")
            except Exception:
                pass

    # 5. Assemble Markdown Briefing
    canonical_url = f"https://github.com/{owner}/{repo}"
    topics_str = ", ".join(f"`{t}`" for t in topics) if topics else "None"
    tree_preview = "\n".join(f"- `{p}`" for p in tree_summary[:40])
    if len(tree_summary) > 40:
        tree_preview += f"\n- *...and {len(tree_summary) - 40} more files*"

    markdown_doc = f"""# GitHub Repository: {owner}/{repo}

> **Source**: [{canonical_url}]({canonical_url})
> **Primary Language**: `{language}` | **Stars**: ⭐ {stars} | **Forks**: 🍴 {forks}
> **Default Branch**: `{default_branch}`
> **Topics**: {topics_str}
> **Ingested At**: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}

## Summary
{description}

---

## Repository Overview & README

{readme_content}

---

## File Structure Highlights

{tree_preview}

"""

    if extra_docs:
        markdown_doc += "\n---\n\n## Repository Documentation\n\n" + "\n".join(extra_docs)

    # 6. Save to Upload Directory
    timestamp = int(time.time())
    clean_filename = f"github_{owner}_{repo}_{timestamp}.md"

    if workspace_id is not None:
        clean_filename, file_path = allocate_workspace_upload_path(workspace_id, clean_filename)
    else:
        clean_filename = sanitize_filename(clean_filename)
        os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
        file_path = os.path.join(settings.UPLOAD_DIR, clean_filename)

    with open(file_path, "w", encoding="utf-8") as f:
        f.write(markdown_doc)

    return clean_filename, file_path


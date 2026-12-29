import os
import re
import time
from urllib.parse import urlparse
import httpx
from bs4 import BeautifulSoup
from fastapi import HTTPException
from backend.config.settings import settings
from backend.utils.file_paths import allocate_workspace_upload_path, sanitize_filename
from backend.utils.ssrf_guard import validate_public_url

USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"

async def extract_web_article(url: str, workspace_id: int | None = None) -> tuple[str, str]:
    """
    Scrapes a public web article or documentation page, cleans it of ads/navigation,
    converts it to structured Markdown, and writes it to the uploads directory.
    Returns: (clean_filename, file_path)
    """
    validated_url = validate_public_url(url)
    parsed = urlparse(validated_url)
    domain = parsed.netloc.replace("www.", "")

    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }

    try:
        async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
            resp = await client.get(validated_url, headers=headers)
            if resp.status_code >= 400:
                raise HTTPException(
                    status_code=400,
                    detail=f"Target webpage returned HTTP status {resp.status_code}."
                )
            html_content = resp.text
    except HTTPException:
        raise
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="Webpage request timed out after 15 seconds.")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to fetch webpage: {str(e)}")

    soup = BeautifulSoup(html_content, "html.parser")

    # 1. Extract Title
    title = None
    og_title = soup.find("meta", property="og:title")
    if og_title and og_title.get("content"):
        title = og_title["content"].strip()
    elif soup.title and soup.title.string:
        title = soup.title.string.strip()
    elif soup.find("h1"):
        title = soup.find("h1").get_text(strip=True)
    
    if not title:
        title = f"Web Article from {domain}"

    # Extract Meta Description
    meta_desc = ""
    og_desc = soup.find("meta", property="og:description") or soup.find("meta", attrs={"name": "description"})
    if og_desc and og_desc.get("content"):
        meta_desc = og_desc["content"].strip()

    # 2. Remove unwanted tags
    for tag in soup(["script", "style", "noscript", "iframe", "svg", "nav", "footer", "header", "aside", "form"]):
        tag.decompose()

    # 3. Locate Main Content Container
    main_container = (
        soup.find("article")
        or soup.find("main")
        or soup.find(attrs={"role": "main"})
        or soup.find("div", class_=re.compile(r"content|article|post|body|entry", re.I))
        or soup.body
    )

    if not main_container:
        main_container = soup

    # 4. Convert Elements to Clean Markdown
    markdown_lines = []
    
    # Title & Frontmatter
    markdown_lines.append(f"# {title}\n")
    markdown_lines.append(f"> **Source URL**: [{validated_url}]({validated_url})")
    markdown_lines.append(f"> **Domain**: `{domain}`")
    markdown_lines.append(f"> **Extracted**: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}")
    if meta_desc:
        markdown_lines.append(f"> **Summary**: {meta_desc}")
    markdown_lines.append("\n---\n")

    # Process block tags
    seen_texts = set()
    for el in main_container.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "p", "ul", "ol", "pre", "blockquote"]):
        tag_name = el.name.lower()
        text = el.get_text(strip=True)
        if not text or len(text) < 3:
            continue

        # Simple deduplication for repeated nav labels
        if text in seen_texts and len(text) < 40:
            continue
        seen_texts.add(text)

        if tag_name == "h1":
            markdown_lines.append(f"\n# {text}\n")
        elif tag_name == "h2":
            markdown_lines.append(f"\n## {text}\n")
        elif tag_name == "h3":
            markdown_lines.append(f"\n### {text}\n")
        elif tag_name in ("h4", "h5", "h6"):
            markdown_lines.append(f"\n#### {text}\n")
        elif tag_name == "blockquote":
            markdown_lines.append(f"\n> {text}\n")
        elif tag_name in ("ul", "ol"):
            list_items = [li.get_text(strip=True) for li in el.find_all("li", recursive=False) if li.get_text(strip=True)]
            if list_items:
                for li_text in list_items:
                    markdown_lines.append(f"* {li_text}")
                markdown_lines.append("")
        elif tag_name == "pre":
            code_text = el.get_text()
            markdown_lines.append(f"\n```\n{code_text}\n```\n")
        else: # paragraph
            markdown_lines.append(f"{text}\n")

    full_markdown = "\n".join(markdown_lines).strip()
    if len(full_markdown) < 150:
        # Fallback if container was too aggressive
        full_text = main_container.get_text(separator="\n\n", strip=True)
        full_markdown = f"# {title}\n\n> Source: {validated_url}\n\n{full_text}"

    # 5. Save to Upload Directory
    safe_slug = re.sub(r'[^a-zA-Z0-9_\-]', '_', title)[:40].strip('_').lower()
    clean_domain = re.sub(r'[^a-zA-Z0-9]', '_', domain)
    timestamp = int(time.time())
    clean_filename = f"web_{clean_domain}_{safe_slug}_{timestamp}.md"

    if workspace_id is not None:
        clean_filename, file_path = allocate_workspace_upload_path(workspace_id, clean_filename)
    else:
        clean_filename = sanitize_filename(clean_filename)
        os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
        file_path = os.path.join(settings.UPLOAD_DIR, clean_filename)

    with open(file_path, "w", encoding="utf-8") as f:
        f.write(full_markdown)

    return clean_filename, file_path


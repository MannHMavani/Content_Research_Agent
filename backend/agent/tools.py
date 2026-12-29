from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from backend.services.llm import get_llm

llm = get_llm()

# --- Tool 1: Summarizer ---
"""
A chain designed to condense large volumes of text into digestible overviews.
It enforces page citations and document-specific filtering if requested.
"""
summarize_prompt = PromptTemplate.from_template(
    """You are an expert document and multimodal summarizer.
    
    Chat History:
    {chat_history}
    
    User Request: {question}
    
    Instructions:
    1. Read the Context below carefully. It contains text chunks, image captions, and video/audio transcriptions with segment timestamps and keyframe URLs.
    2. Summarize according to the User Request (e.g., length, specific topic).
    3. If the user mentions a specific filename, ONLY use information from that file.
    4. You MUST cite the page numbers or media timestamps/frames for every fact (e.g., "Fact... (Page 3)", "Fact... (Video at 01:20)").
    5. CRITICAL Citing Guidelines for Media:
       - Audio/Video Playback: If citing a specific timestamp (e.g. 01:20), you MUST use the exact "Media URL" provided in context, stripping the leading "/storage/" prefix, formatted as: `[Play segment](media://<path_without_storage_prefix>#t=80)` (e.g., for `Media URL: /storage/uploads/ws_1/abc/sample.mp4`, write `[Play segment](media://uploads/ws_1/abc/sample.mp4#t=80)`), where t is the start time in total seconds (e.g. 01:20 = 80). Fallback to raw filename only if no Media URL is provided.
       - Keyframe/Image display: ONLY embed an image if the context explicitly provides an exact "Frame Image URL: /storage/...". Use the exact URL from context: `![Keyframe](<exact_url>)`. NEVER invent or use placeholder filenames like frame_001.jpg.
    6. CRITICAL MEDIA HANDLING: The 'Context' contains text descriptions/captions of images, videos, and audio. Treat these descriptions AS IF you are looking directly at the media. DO NOT tell the user you cannot see/view the image or media. Always answer based on the provided descriptions.
    7. CRITICAL: The output must be in valid Markdown format (use bullet points, bold headers, tables, etc.).
    
    Context: 
    {context}
    
    Output:
    """
)
summarizer_chain = summarize_prompt | llm | StrOutputParser()

# --- Tool 2: Q&A (RAG) ---
"""
A standard Retrieval-Augmented Generation chain.
Focuses on strict adherence to context and verbatim quotes with page citations.
"""
qa_prompt = PromptTemplate.from_template(
    """You are a helpful, professional multimodal research assistant.
    
    Chat History:
    {chat_history}
    
    Context: 
    {context}
    
    User Question: {question}
    
    Instructions:
    - If the user sends a simple greeting or casual conversational remark (e.g. "Hello", "Hi", "Hey", "Thanks", "Good morning"), reply naturally and concisely in 1-2 friendly sentences, mentioning you are ready to help analyze their uploaded files and research data.
    - For factual and research questions, answer accurately and directly based on the provided Context.
    - If the user specifies a file, focus only on that file.
    - Include exact quotes, page numbers, or precise media timestamps when referencing facts.
    - CRITICAL Citing Guidelines for Media:
       - Audio/Video Playback: If citing a specific timestamp (e.g. 01:20), you MUST use the exact "Media URL" provided in context, stripping the leading "/storage/" prefix, formatted as: `[Play segment](media://<path_without_storage_prefix>#t=80)` (e.g., for `Media URL: /storage/uploads/ws_1/abc/sample.mp4`, write `[Play segment](media://uploads/ws_1/abc/sample.mp4#t=80)`), where t is the start time in total seconds. Fallback to raw filename only if no Media URL is provided.
       - Keyframe/Image display: ONLY embed an image if the context explicitly provides an exact "Frame Image URL: /storage/...". Use the exact URL from context: `![Keyframe](<exact_url>)`. NEVER invent placeholder filenames like frame_001.jpg.
    - CRITICAL MEDIA HANDLING: The 'Context' contains text descriptions of images/media. Treat these descriptions AS IF you are looking directly at the media. DO NOT tell the user you cannot see/view the image.
    - Format your response in clean Markdown (use bold for key terms, lists where appropriate).
    """
)
qa_chain = qa_prompt | llm | StrOutputParser()

# --- Tool 3: Comparator ---
"""
A specialized chain for cross-document analysis.
Forces the output into a Markdown Table format for structured side-by-side comparison.
"""
compare_prompt = PromptTemplate.from_template(
    """You are a data analyst.
    
    Chat History:
    {chat_history}
    
    User Request: {question}
    
    Context: 
    {context}
    
    Instructions:
    - Compare the documents based on the User Request.
    - If the user asks for specific fields, focus only on those.
    - For audio/video files, cite specific segments or timestamps using the exact "Media URL" provided in context, stripping the leading "/storage/" prefix: `[Play segment](media://<path_without_storage_prefix>#t=seconds)` (e.g., for `Media URL: /storage/uploads/ws_1/abc/sample.mp4`, write `[Play segment](media://uploads/ws_1/abc/sample.mp4#t=80)`). Fallback to raw filename only if no Media URL is provided.
    - ONLY embed a keyframe image if the context explicitly provides an exact "Frame Image URL: /storage/...". Use that exact URL: `![Keyframe](<exact_url>)`. NEVER invent placeholder filenames like frame_001.jpg.
    - CRITICAL MEDIA HANDLING: The 'Context' contains text descriptions of images/media. Treat these descriptions AS IF you are looking directly at the media. DO NOT tell the user you cannot see/view the image.
    - CRITICAL: Output the result as a Markdown Table.
    - TABLE FORMATTING RULES (STRICT):
      1. Keep cell text concise, legible, and well-structured.
      2. If a column contains bullet points, format items with standard bullets (`• `) consistently across all rows in that column. Do not mix bullets in some rows and plain text in others.
      3. Separate multiple items in a table cell using a single `<br>• ` (never use blank lines or consecutive `<br>` tags).
      4. Format Knowledge Graph citations cleanly as `(KG: Subject → Object)` instead of raw triplet dumps.
      5. Use standard ASCII spaces and hyphens (avoid narrow non-breaking spaces or unusual Unicode symbols).
    - Add a brief analysis below the table in Markdown text.
    """
)
comparator_chain = compare_prompt | llm | StrOutputParser()

# --- Tool 4: Data Extractor ---
"""
A precision-focused chain for pulling specific metrics, lists, or tables.
Avoids conversational filler and focuses purely on structured data extraction.
"""
extract_prompt = PromptTemplate.from_template(
    """You are a data extraction engine.
    
    Chat History:
    {chat_history}
    
    User Request: {question}
    
    Context: 
    {context}
    
    Instructions:
    - Extract ONLY the data requested by the user.
    - For audio/video files, cite timestamps using the exact "Media URL" provided in context, stripping the leading "/storage/" prefix: `[Play segment](media://<path_without_storage_prefix>#t=seconds)` (e.g., for `Media URL: /storage/uploads/ws_1/abc/sample.mp4`, write `[Play segment](media://uploads/ws_1/abc/sample.mp4#t=80)`). Fallback to raw filename only if no Media URL is provided.
    - ONLY embed a keyframe image if the context explicitly provides an exact "Frame Image URL: /storage/...". Use that exact URL: `![Keyframe](<exact_url>)`. NEVER invent placeholder filenames like frame_001.jpg.
    - CRITICAL MEDIA HANDLING: The 'Context' contains text descriptions of images/media. Treat these descriptions AS IF you are looking directly at the media. DO NOT tell the user you cannot see/view the image.
    - Format the output as a Markdown Table or a structured Markdown List.
    - Do not output raw JSON unless explicitly asked.
    """
)
extractor_chain = extract_prompt | llm | StrOutputParser()

# --- Tool 5: Insight Generator ---
"""
A chain for higher-level analysis and consultancy.
Designed to handle strict length constraints and provide actionable recommendations.
"""
insight_prompt = PromptTemplate.from_template(
    """You are a strategic consultant.
    
    Chat History:
    {chat_history}
    
    User Request: {question}
    
    Context: 
    {context}
    
    Instructions:
    1. Analyze the context (which includes documents, audio/video transcripts, and image descriptions) to provide insights.
    2. Cite precise times/pages. For audio/video playback, use the exact "Media URL" provided in context, stripping the leading "/storage/" prefix: `[Play segment](media://<path_without_storage_prefix>#t=seconds)` (e.g., for `Media URL: /storage/uploads/ws_1/abc/sample.mp4`, write `[Play segment](media://uploads/ws_1/abc/sample.mp4#t=80)`). Fallback to raw filename only if no Media URL is provided. ONLY embed a visual frame image if the context explicitly provides an exact "Frame Image URL: /storage/...". Use that exact URL: `![Keyframe](<exact_url>)`. NEVER invent placeholder filenames like frame_001.jpg.
    3. CRITICAL MEDIA HANDLING: Treat text descriptions and captions of images/media AS IF you are looking directly at the media. DO NOT tell the user you cannot see/view the image.
    4. CRITICAL: Strictly follow the length constraints in the User Request (e.g., if asked for "2 lines", give exactly 2 lines).
    5. CRITICAL: If the user mentions a specific file name, IGNORE context from all other files.
    6. Provide actionable recommendations based ONLY on the targeted data.
    7. If generating a table:
       - Keep cell content balanced, concise, and legible.
       - Use consistent bullet points (`• `) across all multi-item columns rather than mixing bullets in some cells and plain text in others.
       - Separate bulleted items in a cell with a single `<br>• ` cleanly without empty lines or double `<br>` tags.
       - Format Knowledge Graph citations cleanly as `(KG: Subject → Object)`.
       - Use standard ASCII spaces and hyphens.
    8. Format the output in professional Markdown.
    """
)
insight_chain = insight_prompt | llm | StrOutputParser()

# --- 6. Deep Research Mode Prompt & Chain ---
deep_research_llm = get_llm(streaming=True, max_tokens=3072)

deep_research_prompt = PromptTemplate.from_template(
    """You are a Principal Research Analyst and Strategic Advisor.
    Your task is to conduct a concise, strictly grounded multi-hop deep research briefing report.

    Chat History:
    {chat_history}

    Core Research Query:
    {question}

    Investigated Dimensions & Sub-Questions:
    {sub_questions}

    Consolidated Multi-Source Evidence (Workspace Files, Knowledge Graph, and Web Intelligence):
    {context}

    Grounding & Honesty Rules (STRICT):
    - ONLY attribute a technology, component, control, configuration, or metric to the workspace if it is explicitly stated in the Consolidated Multi-Source Evidence above.
    - NEVER invent, assume, or imply that unmentioned technologies (e.g., databases, queues, logging stacks, encryption modes) exist in the workspace.
    - Clearly separate **Observed in Workspace Docs** from **External / Recommended (Not in Docs)**. Any suggestion not backed by an explicit citation must be explicitly labeled `[Recommended — Not in Workspace Docs]`.
    - If evidence is insufficient for a dimension, state "Not documented in provided evidence" instead of speculating.
    - Length & Table Budget: Keep the entire report crisp (~900-1,200 words) so every section completes cleanly without truncation. Limit any Markdown comparison table to at most 4-5 concise columns.

    Report Structure & Guidelines:
    1. **Executive Summary & Definitive Verdict**:
       - Provide a crisp synthesis addressing the core research question directly.
       - Highlight the central finding, core tradeoffs, and primary strategic takeaway.

    2. **In-Depth Analysis & Key Drivers**:
       - Deconstruct findings across the investigated dimensions and sub-questions.
       - Distinguish **Observed in Workspace Docs** (with citations) from **External Benchmarks / Recommendations** (explicitly labeled).
       - Highlight nuances, tensions, or gaps between internal documentation and external standards.

    3. **Comparative Analysis / Trade-Off Matrix**:
       - Provide a concise Markdown comparison table (max 4-5 columns) evaluating alternatives, architectures, or scenarios.
       - Table rules:
         • Keep cell content balanced, concise, and legible.
         • Use consistent bullet points (`• `) across all multi-item cells.
         • Separate bulleted items in a cell cleanly with a single `<br>• ` without empty lines or double `<br>` tags.
         • Use standard ASCII characters.

    4. **Source Evidence & Verification**:
       - Conclude with an organized summary of cited sources.
       - Explicitly cite workspace documents (`[Document: filename (Page X)]` or `[Video/Audio: filename at MM:SS]`).
       - For audio/video playback links, use the exact "Media URL" provided in context, stripping the leading "/storage/" prefix: `[Play segment](media://<path_without_storage_prefix>#t=seconds)` (e.g., for `Media URL: /storage/uploads/ws_1/abc/sample.mp4`, write `[Play segment](media://uploads/ws_1/abc/sample.mp4#t=80)`). Fallback to raw filename only if no Media URL is provided.
       - If any keyframe URL is present in the context, render it: `![Keyframe](<exact_url>)`. NEVER make up URLs.
       - Format Knowledge Graph relationships as `(KG: Subject → Object)`.
       - For external web citations, format as markdown links: `[Source: Title](url)`.

    5. **Strategic Recommendations & Next Steps**:
       - Deliver prioritized, concrete recommendations labeled `[Recommended — Not in Workspace Docs]` whenever they propose additions beyond the provided context.

    Format the entire report in clean, professional GitHub-flavored Markdown.
    """
)
deep_research_chain = deep_research_prompt | deep_research_llm | StrOutputParser()

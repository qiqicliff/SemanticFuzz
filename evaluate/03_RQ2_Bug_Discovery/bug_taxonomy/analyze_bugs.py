#!/usr/bin/env python3
"""
Bug Issue Analyzer - 从 xlsx 中的 GitHub issue 链接获取详细信息，使用 LLM 分析 API bug。

读取 pytorch_bug_list.xlsx 和 tensorflow_bug_list.xlsx 中的 issue 链接，
通过 GitHub API 获取 issue 详情（标题、正文、评论、标签等），
调用 LLM 进行结构化分析，提取：
  - API_name:            API 名称
  - Library Version:     触发 bug 时的库版本
  - Error Type:          错误分类（Segfault/Crash/Incorrect Result 等）
  - Trigger Conditions:  触发 bug 的具体条件
  - Status:              是否为新发现 / 已知问题 / 重复
  - Issue Link:          原始 GitHub issue URL
  - Maintainer Response: 维护者的回应内容
  - Confirmation Date:   问题被确认的日期
  - Fix Commit:          修复的 commit 链接
  - Deduplication:       是否有重复 issue / 关联 PR
  - Fuzzing Replay:      之前的 fuzz testing 重放情况
  - Minimal Reproducer:  最小化的复现代码

最终结果写入 result.xlsx，以 API_name 作为第一列。
"""

import os
import sys
import re
import json
import time
import logging
import traceback
import requests
from typing import Optional, Dict, List, Any, Tuple
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

import openpyxl
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side

# ============================================================================
# LLM endpoint configuration (from main/config.py)
# ============================================================================

ENDPOINT = {
    "name": "qwen_80b",
    "api_key": "sk-EWQbljLvEHkStqPW46978103Fd2b4bF6959aE0F85eB0C6Ab",
    "base_url": "http://192.168.131.35:30000/v1",
    "model": "qwen3-next-80b-a3b-instruct",
    "timeout": 120,
}

# ============================================================================
# GitHub API configuration (optional token for higher rate limits)
# ============================================================================
GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN", "")
GITHUB_API_BASE = "https://api.github.com"

# ============================================================================
# Paths
# ============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PYTORCH_XLSX = os.path.join(SCRIPT_DIR, "pytorch_bug_list.xlsx")
TENSORFLOW_XLSX = os.path.join(SCRIPT_DIR, "tensorflow_bug_list.xlsx")
RESULT_XLSX = os.path.join(SCRIPT_DIR, "result.xlsx")

# ============================================================================
# Logging
# ============================================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("bug_analyzer")

# ============================================================================
# Output columns (all in English, API_name is first)
# ============================================================================
OUTPUT_HEADERS = [
    "API_name",
    "Library Version",
    "Error Type",
    "Trigger Conditions",
    "Status",
    "Issue Link",
    "Maintainer Response",
    "Confirmation Date",
    "Fix Commit",
    "Deduplication",
    "Fuzzing Replay",
    "Minimal Reproducer",
]

# ============================================================================
# Helper: parse GitHub issue URL
# ============================================================================
GITHUB_ISSUE_RE = re.compile(
    r"github\.com/([^/]+)/([^/]+)/(?:issues|pull)/(\d+)"
)


def parse_issue_url(url: str) -> Optional[Tuple[str, str, int]]:
    """Parse a GitHub issue/PR URL → (owner, repo, number)."""
    m = GITHUB_ISSUE_RE.search(str(url))
    if m:
        return m.group(1), m.group(2), int(m.group(3))
    return None


# ============================================================================
# GitHub API fetchers
# ============================================================================
def github_headers() -> dict:
    h = {"Accept": "application/vnd.github.v3+json"}
    if GITHUB_TOKEN:
        h["Authorization"] = f"token {GITHUB_TOKEN}"
    return h


def fetch_issue(owner: str, repo: str, number: int) -> Optional[dict]:
    """Fetch a single GitHub issue via REST API."""
    url = f"{GITHUB_API_BASE}/repos/{owner}/{repo}/issues/{number}"
    for attempt in range(3):
        try:
            resp = requests.get(url, headers=github_headers(), timeout=30)
            if resp.status_code == 200:
                return resp.json()
            elif resp.status_code == 403 and "rate limit" in resp.text:
                logger.warning("GitHub rate limit hit, waiting 60s...")
                time.sleep(60)
                continue
            elif resp.status_code == 404:
                logger.warning(f"Issue not found: {url}")
                return None
            else:
                logger.warning(f"GitHub API {resp.status_code}: {url}")
                time.sleep(2 ** attempt)
        except requests.RequestException as e:
            logger.warning(f"Request error (attempt {attempt+1}): {e}")
            time.sleep(2 ** attempt)
    return None


def fetch_issue_comments(owner: str, repo: str, number: int) -> List[dict]:
    """Fetch comments on a GitHub issue."""
    url = f"{GITHUB_API_BASE}/repos/{owner}/{repo}/issues/{number}/comments"
    all_comments = []
    page = 1
    while page <= 5:  # limit to 5 pages (500 comments)
        try:
            resp = requests.get(
                url, headers=github_headers(),
                params={"page": page, "per_page": 100}, timeout=30,
            )
            if resp.status_code == 200:
                comments = resp.json()
                if not comments:
                    break
                all_comments.extend(comments)
                page += 1
            elif resp.status_code == 403:
                time.sleep(60)
                continue
            else:
                break
        except requests.RequestException:
            break
    return all_comments


def fetch_issue_timeline(owner: str, repo: str, number: int) -> List[dict]:
    """Fetch timeline events (cross-references, etc.) for an issue."""
    url = f"{GITHUB_API_BASE}/repos/{owner}/{repo}/issues/{number}/timeline"
    events = []
    page = 1
    while page <= 3:
        try:
            resp = requests.get(
                url, headers={**github_headers(), "Accept": "application/vnd.github.mockingbird-preview+json"},
                params={"page": page, "per_page": 100}, timeout=30,
            )
            if resp.status_code == 200:
                data = resp.json()
                if not data:
                    break
                events.extend(data)
                page += 1
            elif resp.status_code == 403:
                time.sleep(60)
                continue
            else:
                break
        except requests.RequestException:
            break
    return events


# ============================================================================
# LLM client
# ============================================================================
def llm_chat(messages: List[dict], max_tokens: int = 4096) -> str:
    """Send a chat completion request to the LLM endpoint.

    Args:
        messages: OpenAI-format message list.
        max_tokens: Maximum tokens in the response.

    Returns:
        Response text, or empty string on failure.
    """
    url = f"{ENDPOINT['base_url']}/chat/completions"
    headers = {
        "Authorization": f"Bearer {ENDPOINT['api_key']}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": ENDPOINT["model"],
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.1,  # low temperature for factual extraction
    }
    for attempt in range(3):
        try:
            resp = requests.post(
                url, headers=headers, json=payload,
                timeout=ENDPOINT["timeout"],
            )
            if resp.status_code == 200:
                data = resp.json()
                content = data["choices"][0]["message"]["content"]
                return content.strip() if content else ""
            else:
                logger.warning(f"LLM API error {resp.status_code}: {resp.text[:200]}")
                time.sleep(5 * (attempt + 1))
        except requests.RequestException as e:
            logger.warning(f"LLM request error (attempt {attempt+1}): {e}")
            time.sleep(5 * (attempt + 1))
    return ""


# ============================================================================
# Issue content assembly for LLM prompt
# ============================================================================
def assemble_issue_text(
    api_name: str,
    issue_url: str,
    issue_data: Optional[dict],
    comments: List[dict],
) -> str:
    """Assemble the issue content into a text block for LLM analysis."""
    parts = []

    parts.append(f"## API Name: {api_name}")
    parts.append(f"## Issue URL: {issue_url}")

    if issue_data:
        parts.append(f"### Title: {issue_data.get('title', 'N/A')}")
        parts.append(f"### State: {issue_data.get('state', 'N/A')}")
        parts.append(f"### Created: {issue_data.get('created_at', 'N/A')}")
        parts.append(f"### Updated: {issue_data.get('updated_at', 'N/A')}")
        parts.append(f"### Closed: {issue_data.get('closed_at', 'N/A')}")

        labels = [lb["name"] for lb in issue_data.get("labels", [])]
        parts.append(f"### Labels: {', '.join(labels) if labels else 'None'}")

        parts.append(f"### Body:")
        parts.append(issue_data.get("body", "No body") or "No body")

        # Check for linked PRs
        if issue_data.get("pull_request"):
            parts.append(f"### Linked PR: {issue_data['pull_request'].get('html_url', '')}")

    if comments:
        parts.append(f"\n### Comments ({len(comments)}):")
        for i, comment in enumerate(comments[:30], 1):  # limit to first 30 comments
            user = comment.get("user", {}).get("login", "unknown")
            body = comment.get("body", "")
            created = comment.get("created_at", "")
            # Truncate long comments
            if len(body) > 2000:
                body = body[:2000] + "...[truncated]"
            parts.append(f"--- Comment #{i} by {user} at {created} ---")
            parts.append(body)

    return "\n".join(parts)


# ============================================================================
# LLM analysis prompt (English)
# ============================================================================
ANALYSIS_SYSTEM_PROMPT = """You are an expert software bug analyst specializing in deep learning framework bugs. You analyze GitHub issues related to API bugs in PyTorch and TensorFlow.

Given the full text of a GitHub issue (including title, body, labels, and comments), extract the following information in JSON format. Be thorough and precise. If a piece of information is not available in the issue text, use null or "N/A" as appropriate.

## Output JSON schema:
{
  "API_name": "The exact API function/class name that has the bug (e.g., torch.nn.Conv2d, tf.raw_ops.AddV2)",
  "Library Version": "The library version(s) where the bug exists (e.g., 'PyTorch 2.5.0', 'TensorFlow 2.16.0'). Include version range if mentioned.",
  "Error Type": "The error/crash type. Standardize to one of: Segfault, Crash, Inconsistent Results, Memory Leak, NaN/Inf Output, Hang/Deadlock, Performance Regression, Incorrect Gradient, Shape Mismatch, Type Error, or other specific type.",
  "Trigger Conditions": "The specific conditions that trigger the bug. Include: input shapes, data types, parameter values, hardware (CPU/GPU/TPU), and any other relevant context. Be precise and detailed.",
  "Status": "Status classification: 'New' if this is a newly reported unique bug, 'Known' if already known/tracked, 'Duplicate' if marked as duplicate of another issue. Include the duplicate issue number if applicable.",
  "Issue Link": "The exact GitHub issue URL.",
  "Maintainer Response": "Summary of the maintainer's response. Include: whether they acknowledged the bug, asked for more info, assigned someone, or provided analysis. Quote key statements if relevant.",
  "Confirmation Date": "The date when the bug was first confirmed/acknowledged by maintainers or labeled as 'confirmed'/'triaged'. Use ISO format YYYY-MM-DD.",
  "Fix Commit": "The fix commit hash(es) or PR link(s). List all related fix PRs mentioned in the issue or linked. Format: 'https://github.com/owner/repo/pull/NUMBER'.",
  "Deduplication": "Deduplication analysis: list any other issues or PRs that are related/duplicates of this bug. Note if this issue was linked to other reports. State 'No duplicates found' if no related issues are mentioned.",
  "Fuzzing Replay": "If fuzz testing results are mentioned in the issue or comments, describe them here. Include: which fuzzer was used, whether the bug was found by fuzzing, and whether it's reproducible. If no fuzz testing is mentioned, state 'No fuzz testing mentioned'.",
  "Minimal Reproducer": "Extract or reconstruct the minimal code to reproduce the bug. Include imports, API calls with specific parameters, and expected vs actual behavior. Format as a Python code block. If the issue contains code, extract the most minimal version. If no code is provided, state 'No reproduction code provided'."
}

## Important:
- Return ONLY valid JSON, no markdown code fences, no extra text.
- All values should be in English.
- Ensure all string values are properly escaped for JSON.
- Be concise but complete in each field.
"""


def analyze_issue(api_name: str, issue_url: str, issue_text: str) -> Optional[dict]:
    """Send issue text to LLM and parse structured JSON result."""
    user_prompt = f"""Please analyze the following GitHub issue and extract structured information:

{issue_text}

Return ONLY valid JSON matching the specified schema. Do not include markdown code fences or extra commentary."""

    messages = [
        {"role": "system", "content": ANALYSIS_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    response = llm_chat(messages, max_tokens=4096)

    if not response:
        logger.error(f"LLM returned empty response for {api_name}")
        return None

    # Try to extract JSON from response (handle possible markdown fences)
    json_str = response.strip()
    # Remove ```json fences if present
    if json_str.startswith("```"):
        json_str = re.sub(r"^```(?:json)?\s*\n?", "", json_str)
        json_str = re.sub(r"\n?```\s*$", "", json_str)

    try:
        result = json.loads(json_str)
        return result
    except json.JSONDecodeError as e:
        logger.warning(f"JSON parse error for {api_name}: {e}")
        # Try to extract JSON object from the text
        match = re.search(r'\{.*\}', response, re.DOTALL)
        if match:
            try:
                result = json.loads(match.group(0))
                return result
            except json.JSONDecodeError:
                pass
        logger.error(f"Failed to parse LLM response for {api_name}")
        logger.debug(f"Raw response: {response[:500]}")
        return None


# ============================================================================
# Read xlsx input
# ============================================================================
def read_bug_list(xlsx_path: str) -> List[Tuple[str, str]]:
    """Read bug list xlsx, return list of (api_name, issue_link)."""
    wb = openpyxl.load_workbook(xlsx_path)
    ws = wb.active
    bugs = []
    for row in ws.iter_rows(min_row=2, max_row=ws.max_row, values_only=True):
        api_name = row[0]
        issue_link = row[1]
        if api_name and issue_link:
            # Clean up whitespace
            api_name = str(api_name).strip()
            issue_link = str(issue_link).strip()
            if issue_link and "github.com" in issue_link:
                bugs.append((api_name, issue_link))
    wb.close()
    return bugs


# ============================================================================
# Process a single bug
# ============================================================================
def process_single_bug(
    api_name: str,
    issue_url: str,
    index: int,
    total: int,
) -> Optional[dict]:
    """Fetch issue details from GitHub and analyze with LLM.

    Returns a dict with all OUTPUT_HEADERS keys, or None on failure.
    """
    logger.info(f"[{index}/{total}] Processing: {api_name}")

    parsed = parse_issue_url(issue_url)
    if not parsed:
        logger.warning(f"  Could not parse URL: {issue_url}")
        return {
            "API_name": api_name,
            "Library Version": "N/A",
            "Error Type": "N/A",
            "Trigger Conditions": "N/A",
            "Status": "N/A",
            "Issue Link": issue_url,
            "Maintainer Response": "URL parse failed",
            "Confirmation Date": "N/A",
            "Fix Commit": "N/A",
            "Deduplication": "N/A",
            "Fuzzing Replay": "N/A",
            "Minimal Reproducer": "N/A",
        }

    owner, repo, number = parsed
    logger.info(f"  Fetching {owner}/{repo}#{number} ...")

    # Fetch issue data
    issue_data = fetch_issue(owner, repo, number)
    if issue_data is None:
        logger.warning(f"  Failed to fetch issue data for {api_name}")

    # Fetch comments
    comments = fetch_issue_comments(owner, repo, number)
    logger.info(f"  Got {len(comments)} comments")

    # Assemble text for LLM
    issue_text = assemble_issue_text(api_name, issue_url, issue_data, comments)

    # Truncate if too long (LLM context limit)
    max_chars = 20000
    if len(issue_text) > max_chars:
        issue_text = issue_text[:max_chars] + "\n\n...[content truncated due to length]"

    # Send to LLM for analysis
    logger.info(f"  Sending to LLM for analysis...")
    result = analyze_issue(api_name, issue_url, issue_text)

    if result is None:
        logger.warning(f"  LLM analysis failed for {api_name}")
        # Return partial result with what we know
        return {
            "API_name": api_name,
            "Library Version": "N/A",
            "Error Type": "N/A",
            "Trigger Conditions": "N/A",
            "Status": "N/A",
            "Issue Link": issue_url,
            "Maintainer Response": "LLM analysis failed",
            "Confirmation Date": "N/A",
            "Fix Commit": "N/A",
            "Deduplication": "N/A",
            "Fuzzing Replay": "N/A",
            "Minimal Reproducer": "N/A",
        }

    # Ensure all expected keys are present
    for key in OUTPUT_HEADERS:
        if key not in result:
            result[key] = "N/A"

    # Ensure issue link is correct
    result["Issue Link"] = issue_url
    if result.get("API_name") == "N/A" or not result.get("API_name"):
        result["API_name"] = api_name

    logger.info(f"  ✓ Analysis complete for {api_name}")
    return result


# ============================================================================
# Write result xlsx
# ============================================================================
def write_result_xlsx(results: List[dict], output_path: str):
    """Write analysis results to an xlsx file with formatting."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Bug Analysis Results"

    # -- Header row --
    header_font = Font(name="Microsoft YaHei", size=11, bold=True, color="FFFFFF")
    header_fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
    header_alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    thin_border = Border(
        left=Side(style="thin"),
        right=Side(style="thin"),
        top=Side(style="thin"),
        bottom=Side(style="thin"),
    )

    for col_idx, header in enumerate(OUTPUT_HEADERS, 1):
        cell = ws.cell(row=1, column=col_idx, value=header)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = header_alignment
        cell.border = thin_border

    # -- Data rows --
    data_font = Font(name="Microsoft YaHei", size=10)
    data_alignment = Alignment(vertical="top", wrap_text=True)

    for row_idx, result in enumerate(results, 2):
        for col_idx, key in enumerate(OUTPUT_HEADERS, 1):
            value = result.get(key, "N/A")
            # Convert lists/dicts to string
            if isinstance(value, (list, dict)):
                value = json.dumps(value, ensure_ascii=False, indent=2)
            cell = ws.cell(row=row_idx, column=col_idx, value=value)
            cell.font = data_font
            cell.alignment = data_alignment
            cell.border = thin_border

    # -- Column widths --
    col_widths = {
        "API_name": 30,
        "Library Version": 20,
        "Error Type": 22,
        "Trigger Conditions": 40,
        "Status": 20,
        "Issue Link": 40,
        "Maintainer Response": 40,
        "Confirmation Date": 16,
        "Fix Commit": 35,
        "Deduplication": 35,
        "Fuzzing Replay": 35,
        "Minimal Reproducer": 50,
    }
    for col_idx, key in enumerate(OUTPUT_HEADERS, 1):
        ws.column_dimensions[openpyxl.utils.get_column_letter(col_idx)].width = col_widths.get(key, 20)

    # Freeze header row
    ws.freeze_panes = "A2"

    # Auto-filter
    ws.auto_filter.ref = ws.dimensions

    wb.save(output_path)
    logger.info(f"Results written to {output_path}")


# ============================================================================
# Main
# ============================================================================
def main():
    """Main pipeline: read xlsx → fetch issues → LLM analyze → write result."""
    start_time = time.time()

    # Check input files
    input_files = []
    if os.path.exists(PYTORCH_XLSX):
        input_files.append(("PyTorch", PYTORCH_XLSX))
    if os.path.exists(TENSORFLOW_XLSX):
        input_files.append(("TensorFlow", TENSORFLOW_XLSX))

    if not input_files:
        logger.error(f"No input xlsx files found in {SCRIPT_DIR}")
        sys.exit(1)

    # Read all bugs
    all_bugs = []  # List of (library, api_name, issue_url)
    for lib_name, path in input_files:
        bugs = read_bug_list(path)
        logger.info(f"Loaded {len(bugs)} bugs from {lib_name} list")
        for api_name, url in bugs:
            all_bugs.append((lib_name, api_name, url))

    logger.info(f"Total bugs to process: {len(all_bugs)}")

    # Process each bug
    results: List[dict] = []
    success_count = 0
    fail_count = 0

    # Use sequential processing to be gentle on APIs
    for i, (lib_name, api_name, issue_url) in enumerate(all_bugs, 1):
        # Add a small delay between requests to avoid rate limiting
        if i > 1:
            time.sleep(1.0)

        result = process_single_bug(api_name, issue_url, i, len(all_bugs))

        if result:
            # Prepend library info
            result["API_name"] = f"[{lib_name}] {result.get('API_name', api_name)}"
            results.append(result)
            if result.get("Maintainer Response") not in ("LLM analysis failed", "URL parse failed"):
                success_count += 1
            else:
                fail_count += 1
        else:
            fail_count += 1
            results.append({
                "API_name": f"[{lib_name}] {api_name}",
                "Library Version": "N/A",
                "Error Type": "N/A",
                "Trigger Conditions": "N/A",
                "Status": "N/A",
                "Issue Link": issue_url,
                "Maintainer Response": "Processing failed",
                "Confirmation Date": "N/A",
                "Fix Commit": "N/A",
                "Deduplication": "N/A",
                "Fuzzing Replay": "N/A",
                "Minimal Reproducer": "N/A",
            })

    # Write result
    write_result_xlsx(results, RESULT_XLSX)

    elapsed = time.time() - start_time
    logger.info("=" * 60)
    logger.info(f"ANALYSIS COMPLETE — {elapsed:.1f}s")
    logger.info(f"  Total:  {len(all_bugs)} bugs")
    logger.info(f"  Success: {success_count}")
    logger.info(f"  Failed:  {fail_count}")
    logger.info(f"  Output:  {RESULT_XLSX}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
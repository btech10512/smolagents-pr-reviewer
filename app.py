from smolagents import CodeAgent,DuckDuckGoSearchTool,load_tool,tool, LiteLLMModel, VisitWebpageTool
import datetime
import requests
import pytz
import yaml
from tools.final_answer import FinalAnswerTool
import re
# import httpx
from fastapi import FastAPI, HTTPException

import os
from Gradio_UI import GradioUI

# app = FastAPI()
# Below is an example of a tool that does nothing. Amaze us with your creativity !
@tool
def fetch_pr_diff(pr_url : str) -> str:
    """
    A tool that fetches the title, author, description, and unified code diff of a GitHub Pull Request for code review.
    Args:
        pr_url: An URL representing a valid pull request url which contains information of the owner, repository name and the pull number (e.g., https://github.com/owner/repo/pull/123).
    """
    PATTERN = re.compile(r".*?https?://github\.com/([^/\s]+)/([^/\s]+)/pull/(\d+)")
    match = PATTERN.match(pr_url)
    if match is None:
        return "Error: Invalid GitHub PR URL. Expected format: https://github.com/owner/repo/pull/123"
    owner, repo, pull_number = match.groups()

    api_url = f"https://api.github.com/repos/{owner}/{repo}/pulls/{pull_number}"
    base_headers = {
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "guardpr-agent"
    }
    json_headers = {**base_headers, "Accept": "application/vnd.github+json"}
    diff_headers = {**base_headers, "Accept": "application/vnd.github.diff"}
    try:
        meta_response = requests.get(api_url, headers=json_headers, timeout=10)
        diff_response = requests.get(api_url, headers=diff_headers, timeout=10)
    except requests.RequestException as e:
        return f"Error: Network failure while contacting GitHub: {e}"
    
    for response in (meta_response, diff_response):
        if response.status_code == 404:
            return f"Error: Pull request #{pull_number} in {owner}/{repo} was not found (or requires authentication for a private repo)."
        if response.status_code == 403:
            return "Error: GitHub API rate limit exceeded or access forbidden (403). Check GITHUB_TOKEN."
        if response.status_code != 200:
            return f"Error: GitHub API returned HTTP {response.status_code}: {response.text[:200]}"
        # if not response.text.strip():
        #     return f"PR #{pull_number} in {owner}/{repo} has an empty diff (no file changes)."
        # return response.text
    
    meta = meta_response.json()
    title = meta.get("title", "No title")
    author = (meta.get("user") or {}).get("login", "unknown")
    base_branch = (meta.get("base") or {}).get("ref", "unknown")
    head_branch = (meta.get("head") or {}).get("ref", "unknown")

    raw_body = (meta.get("body") or "No description provided.").strip()
    body = raw_body[:800] + ("... [truncated]" if len(raw_body) > 800 else "")
    # diff_text = diff_response.text.strip() or "No file changes in diff."

    raw_diff = diff_response.text.strip()
    files_line = "None"
    if raw_diff:
        noisy_suffixes = (".lock", "package-lock.json", "yarn.lock", ".min.js", ".gitignore")
        chunks = ("\n" + raw_diff).split("\ndiff --git ")[1:]
        kept_chunks = [
            chunk for chunk in chunks
            if not chunk.splitlines()[0].strip().endswith(noisy_suffixes)
        ]
        file_names = [
         chunk.splitlines()[0].split(" b/")[-1].strip()
         for chunk in kept_chunks
        ]
        files_line = ", ".join(file_names) if file_names else "None"
        diff_text = (
            "diff --git " + "\ndiff --git ".join(kept_chunks)
            if kept_chunks
            else "Only lockfiles or minified files were changed."
        )
    else:
        diff_text = "No file changes in diff."

    full_output = (
        f"PR #{pull_number}: {title}\n"
        f"Author: {author} | Merge: {head_branch} -> {base_branch}\n"
        f"Files Changed: {files_line}\n"
        f"Description:\n{body}\n\n"
        f"=== DIFF ===\n"
        f"{diff_text}"
    )
    if len(full_output) > 3500:
        truncation_note = "\n\n... [Diff truncated at 3500 characters]"
        return full_output[: 3500 - len(truncation_note)] + truncation_note
    return full_output
    # return f"owner is: {owner} and the repo name is: {repo} and the pull number is #{pull_number}"

@tool
def my_custom_tool(arg1:str, arg2:int)-> str: #it's import to specify the return type
    #Keep this format for the description / args / args description but feel free to modify the tool
    """A tool that does nothing yet 
    Args:
        arg1: the first argument
        arg2: the second argument
    """
    return "What magic will you build ?"

@tool
def get_current_time_in_timezone(timezone: str) -> str:
    """A tool that fetches the current local time in a specified timezone.
    Args:
        timezone: A string representing a valid timezone (e.g., 'America/New_York').
    """
    try:
        # Create timezone object
        tz = pytz.timezone(timezone)
        # Get current time in that timezone
        local_time = datetime.datetime.now(tz).strftime("%Y-%m-%d %H:%M:%S")
        return f"The current local time in {timezone} is: {local_time}"
    except Exception as e:
        return f"Error fetching time for timezone '{timezone}': {str(e)}"
@tool
def get_weather(city: str) -> str:
    """Fetches the current weather summary and temperature for a given city.
    Use this tool whenever the user asks about current weather conditions in a city.

    Args:
        city: The name of the city to check weather for (e.g., "Jamnagar", "Bangalore").
    """
    response = requests.get(f"https://wttr.in/{city}?format=3", timeout=10)
    if response.status_code != 200:
        return f"Error: Could not fetch weather for {city}."
    return response.text.strip()

final_answer = FinalAnswerTool()
web_search = DuckDuckGoSearchTool()
web_site_search = VisitWebpageTool(max_output_length=8000)

# If the agent does not answer, the model is overloaded, please use another model or the following Hugging Face Endpoint that also contains qwen2.5 coder:
# model_id='https://pflgm2locj2t89co.us-east-1.aws.endpoints.huggingface.cloud' 

model = LiteLLMModel(
    model_id="ollama_chat/qwen2.5-coder:7b",
    api_base="http://localhost:11434",
    num_ctx=16384,
)

# Import tool from Hub
image_generation_tool = load_tool("agents-course/text-to-image", trust_remote_code=True)

with open("prompts.yaml", 'r') as stream:
    prompt_templates = yaml.safe_load(stream)
    
agent = CodeAgent(
    model=model,
    tools=[final_answer, get_current_time_in_timezone, web_search, web_site_search, fetch_pr_diff], ## add your tools here (don't remove final answer)
    additional_authorized_imports=["requests", "bs4"],
    max_steps=4,
    verbosity_level=1,
    grammar=None,
    planning_interval=None,
    name=None,
    description=None,
)


GradioUI(agent).launch()
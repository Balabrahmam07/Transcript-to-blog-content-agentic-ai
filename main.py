import os
import re
import time
from dotenv import load_dotenv
from typing import TypedDict
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders import YoutubeLoader
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, START, END

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")


class StateAgent(TypedDict):
    """
    This dictionary represents the 'memory' of our agent.
    Each key holds data that will be populated by different nodes.
    """
    url: str
    video_id: str
    transcript: str
    title: str
    blog_content: str

# LLM Model: Google Generativ AI
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.7)
time.sleep(10)

def transcript_node(state:StateAgent) -> dict:
    """Node 1: Extract youtube video ID and Fetch raw transcript."""

    print("\nFETCHING TRANSCRIPT...\n")
    url = state["url"]

    # Extract video ID from Regex
    video_id_match = re.search(r'(?:v=|\/shorts\/|\/embed\/|\/v\/|youtu\.be\/|\/watch\?v=)([^#\&\?]+)', url)

    if not video_id_match:
        raise ValueError("Invalid YouTube URL, Please provide a valid YouTube video URL.\n")

    video_id = video_id_match.group(1)
    print(f"Extracted video ID: {video_id}\n")
    time.sleep(2)

    # Fetch transcript using langchain community loaders
    try:
        loader = YoutubeLoader.from_youtube_url(url, add_video_info=False, language=["en"])
        docs = loader.load()
        
        # LangChain loaders return a list of Document objects.
        # We join their .page_content string attributes together.
        full_transcript = " ".join([doc.page_content for doc in docs])

        print("Transcript fetched successfully.\n")
        time.sleep(2)
        return {
            "video_id": video_id,
            "transcript": full_transcript
        }
    except Exception as e:
        print(f"Error fetching transcript: {e}")
        return {
            "video_id": video_id,
            "transcript": f"Error: Could not retrieve transcript. {str(e)}" 
        }

def generate_title(state: StateAgent) -> dict:

    """Node 2: Generate a catchy and SEO-friendly title for the blog post based on the transcript."""

    print("GENERATING TITLE...\n")
    time.sleep(2)

    transcript = state["transcript"]
    video_id = state["video_id"]

    # Check if Node 1 Failed
    if transcript.startswith("Error:"):
        return {f"title" : f"Error: Could not generate title due to transcript retrieval issue for {video_id}.\n"}

    time.sleep(20)

    prompt = (
        f"You are a professional blog editor. Read the following YouTube video transcript "
        f"and create a single, catchy, SEO-optimized blog post title. "
        f"Return ONLY the title text, nothing else.\n\n"
        f"Transcript:\n{transcript[:6000]}"
    )

    try:
        response = llm.invoke([HumanMessage(content=prompt)])

        title = response.content.strip().strip('"').strip('*')
        print(f"Title: {title}\n")
        time.spleep(2)
    
        return{
            "title": title
        }
    except (Exception, KeyboardInterrupt) as e:
        clean_title = "Untitled Blog Post (LLM Error)"
        print(f"title: {clean_title}\n")
        print(f"LLM Error in Title Generation: {e}\n")
        return {
            "title": clean_title
        }

def generate_blog_content(state: StateAgent) -> dict:
    
    
    """Node 3: Generate a detailed blog post based on the transcript and title."""

    print("GENERATING BLOG CONTENT...\n")
    time.sleep(2)
    
    transcript = state["transcript"]
    title = state["title"]

    if title.startswith("Error:") or transcript.startswith("Error:"):
        return {"blog_content": "Error: Cannot generate blog post due to upstream failures."}
    
    time.sleep(20)

    prompt = (
        f"You are an expert technical blogger. Write a comprehensive, highly engaging "
        f"blog post based on this YouTube transcript.\n\n"
        f"Use the following generated title:\n# {title}\n\n"
        f"Requirements:\n"
        f"- Write in a conversational yet professional tone.\n"
        f"- Break down the content into logical sections with descriptive subheadings (##, ###).\n"
        f"- Include an engaging introduction and a strong, action-oriented conclusion.\n"
        f"- Use bullet points and code blocks/bold text where appropriate to make it highly scannable.\n\n"
        f"Transcript Data:\n{transcript[:8000]}" 
    )

    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        blog_content = response.content.strip()

        print("Generated Blog Content Successfully.\n")
        time.sleep(2)

        return{
            "blog_content": blog_content
        }
    except (Exception, KeyboardInterrupt) as e:
        print(f"LLM Error in Blog Content Generation: {e}\n")
        return {"blog_content": "Error: Failed to generate blog content due to LLM error."}
    

# Initialize the StateGraph with our custom AgentState schema
work_flow = StateGraph(StateAgent)

# Nodes into Graph
work_flow.add_node("Transcript", transcript_node)
work_flow.add_node("Title", generate_title)
work_flow.add_node("BlogContent", generate_blog_content)

# Connecting the nodes using Edges
work_flow.add_edge(START, "Transcript")
work_flow.add_edge("Transcript", "Title")
work_flow.add_edge("Title", "BlogContent")
work_flow.add_edge("BlogContent", END)

main_graph = work_flow.compile()

if __name__ == "__main__":
    user_url = input("\nEnter YouTube URL: ").strip()
    time.sleep(2)
    
    if user_url:
        initial_state = {
            "url": user_url,
            "video_id": "",
            "transcript": "",
            "title": "",
            "blog_content": ""
        }
        
        final_state = main_graph.invoke(initial_state)
        
        print("\n" + "="*40)
        print(f"FINAL TITLE: {final_state.get('title')}")
        print("="*40)
        print(f"\nBLOG CONTENT:\n\n{final_state.get('blog_content')}\n")
    else:
        print("No URL provided. Exiting.")
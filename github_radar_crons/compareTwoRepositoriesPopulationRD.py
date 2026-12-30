from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from api.ollama import chat_multi
import json
from api.repositories import (
    fetch_repositories, 
    saveAiReposComparaisons, 
    getAiRepoAnalysisByNameAndOwner, 
    saveAiRepoAnalysis
)
from utils import count_tokens, convertToVector

model = SentenceTransformer('sentence-transformers/sentence-t5-xl')


# Function to compute similarity score
def similarity_score(a, b):
    try:
        return cosine_similarity(convertToVector(a, 30000), convertToVector(b, 30000))[0][0]
    except Exception as e:
        print(f"Error computing similarity: {e}")
        return 0.0


# Function to summarize a project's README content using AI
def get_repo_summary_from_ai(readme):
    instruction_text = """
### TASK OVERVIEW ###

#### INPUT FORMAT:
- You will be provided with the text of a GitHub README file.

#### YOUR TASK:
1. **Translation**: If the README content is not entirely in English, translate the entire content into English first.
2. **Summarization**: From the (translated) README, extract:
   - **Main Idea** – The primary concept or purpose of the project.
   - **Problem Solved** – The specific issue or need the project addresses.

#### OUTPUT FORMAT:
- Return a **valid JSON object only**, structured as follows:

```json
{
    "main_idea": "[The project's main idea]",
    "solving": "[The problem the project solves]"
}
IMPORTANT NOTES: 
📜 Strictly return JSON – No extra text, explanations, or introductions.
🌍 All extracted content must be in English.
⚠️ If information is missing, infer from the README or return an empty string.
🔄 Ensure valid JSON formatting, including proper character escaping.
"""
    formatted_input = readme
    seeded_prompt = "{" # You can add any pre-seeding context here if needed
    
    try:
        response = chat_multi([
            {"role": "system", "content": instruction_text},
            {"role": "user", "content": formatted_input},
            {"role": "assistant", "content": seeded_prompt}
        ])
        response_content = response['message']['content'].strip()

        # Ensure response starts with '{' and ends with '}' (fallback if needed)
        if not response_content.startswith("{"):
            response_content = "{" + response_content
        if not response_content.endswith("}"):
            response_content += "}"

        try:
            summary = json.loads(response_content)  
        except json.JSONDecodeError as e:
            print(f"JSON decode error: {e}. Response content: {response_content}")
            summary = {"main_idea": "", "solving": ""}
        
        # Check that the structure is exactly {"main_idea": "", "solving": ""}
        if not (isinstance(summary, dict) and "main_idea" in summary and "solving" in summary):
            print(f"Invalid summary structure. Got: {summary}")
            summary = {"main_idea": "", "solving": ""}
        else:
            # Verify that 'main_idea' and 'solving' are strings; if not, convert them to string
            if not isinstance(summary["main_idea"], str):
                summary["main_idea"] = str(summary["main_idea"])
            if not isinstance(summary["solving"], str):
                summary["solving"] = str(summary["solving"])
        return summary
    except Exception as e:
        print(f"Error during AI summarization: {e}")
        return {"main_idea": "", "solving": ""}

def get_repo_summary(repo):
    apiRes = getAiRepoAnalysisByNameAndOwner(repo['name'], repo['owner_name'])
    if apiRes: 
        return json.loads(apiRes['content'])
    else:
        repo_summary = get_repo_summary_from_ai(repo['readme'])
        # Only save analysis if both main_idea and solving are non-empty strings
        if repo_summary.get("main_idea", "").strip() and repo_summary.get("solving", "").strip():
            try:
                saveAiRepoAnalysis({
                    "repo_name": repo['name'],
                    "repo_owner": repo['owner_name'],
                    "content": json.dumps(repo_summary)
                })
            except Exception as e:
                print(f"Error saving repo analysis for {repo['name']}: {e}")
        return repo_summary

# Compare two repositories: React vs Vue
def compareTwoRepositoriesPopulation(studied_list, list_to_compare_with): 
    result= []

    # Fetch and summarize README content for Vue projects
    #studied_list_summaries = {}
    #for repo in studied_list:
        #repo_summary = get_repo_summary(repo)
        #print(repo_summary)
        #studied_list_summaries[repo['name'] + '_' + repo['owner_name']] = repo_summary['main_idea'] + ' ' +  repo_summary['solving'] # Summarize the README

    # Fetch and summarize README content for React projects
    #list_to_compare_with_summaries = {}
    #for repo in list_to_compare_with:
        #repo_summary = get_repo_summary(repo)
        #print(repo_summary)
        #list_to_compare_with_summaries[repo['name'] + '_' + repo['owner_name']] = repo_summary['main_idea'] + ' ' +  repo_summary['solving'] # Summarize the README


    for studied_repo in studied_list:
        scores = [(repo_to_compare.get("name"), similarity_score(studied_repo.get("readme"), repo_to_compare.get("readme"))) for repo_to_compare in list_to_compare_with]
        if scores:
            closest_match = max(scores, key=lambda x: x[1])
            print({
                "repo_studied": studied_repo.get("name"),
                "similar_repo": closest_match[0],
                "value": closest_match[1]
            })
            result.append({
                "repo_studied": studied_repo.get("name"),
                "similar_repo": closest_match[0],
                "value": closest_match[1]
            })
        else:
            print(f"- {studied_repo.get("name")} (No repositories available for comparison)")
    return result

#trendingTypes = ["global"]
#for trendingType in trendingTypes:
    #reactRepos = fetch_repositories({"languages": "React", "languagesOperation": "OR", "hasReadMe": "true", "trendingTypes": "last_6_months", "trendingTypesOperation": "OR", "limit": 1000})
    #vueRepos = fetch_repositories({"languages": "Vue", "languagesOperation": "OR", "hasReadMe": "true", "trendingTypes": "global", "trendingTypesOperation": "OR", "limit": 1000})
    #reactRepos = [{"name": repo["name"], "owner_name": repo['owner_name'], "description": repo["description"], "readme":  repo["readme_content"]} for repo in reactRepos["items"]]
    #vueRepos = [{"name": repo["name"], "owner_name": repo['owner_name'], "description": repo["description"], "readme":  repo["readme_content"]} for repo in vueRepos["items"]]
    #print(len(reactRepos))
    #print(len(vueRepos))
    #res = compareTwoRepositoriesPopulation(reactRepos, vueRepos)
    #print(res)
    #saveAiReposComparaisons({"name": f"compareTwoRepositoriesPopulation_{trendingType}", "type": "compareTwoRepositoriesPopulation", "content": json.dumps(res, default=float)})
    
reactRepos = fetch_repositories({"languages": "React", "languagesOperation": "OR", "hasReadMe": "true", "trendingTypes": "global", "trendingTypesOperation": "OR", "limit": 1000})
vueRepos = fetch_repositories({"languages": "Vue", "languagesOperation": "OR", "hasReadMe": "true", "trendingTypes": "global", "trendingTypesOperation": "OR", "limit": 1000})
vueRepos = [{"name": repo["name"], "readme": repo["readme_content"], "owner_name": repo['owner_name']} for repo in vueRepos["items"]]
reactRepos = [{"name": repo["name"], "readme": repo["readme_content"], "owner_name": repo['owner_name']} for repo in reactRepos["items"]]
compareTwoRepositoriesPopulation(reactRepos, vueRepos)
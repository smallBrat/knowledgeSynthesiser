import os
import json
import time
import requests
from typing import List, Dict, Optional
from urllib.parse import urlparse


def get_domain_from_url(url: str) -> str:
    """Extract and normalize domain name from URL."""
    try:
        parsed = urlparse(url)
        domain = parsed.netloc.lower()
        # Remove www. prefix for normalization
        if domain.startswith('www.'):
            domain = domain[4:]
        return domain
    except Exception:
        return "unknown"


def is_authoritative_domain(domain: str) -> bool:
    """Check if domain is from authoritative sources."""
    authoritative_tlds = ['.edu', '.gov', '.org']
    authoritative_domains = [
        'wikipedia.org',
        'github.com',
        'stackoverflow.com',
        'medium.com',
        'arxiv.org',
        'springer.com',
        'sciencedirect.com',
        'nature.com',
        'ieee.org',
        'acm.org',
        'mit.edu',
        'stanford.edu'
    ]
    
    # Check TLDs
    for tld in authoritative_tlds:
        if domain.endswith(tld):
            return True
    
    # Check specific domains
    for auth_domain in authoritative_domains:
        if domain == auth_domain or domain.endswith('.' + auth_domain):
            return True
    
    return False


def search_google(query: str, api_key: str, cse_id: str, num_results: int = 10) -> List[Dict]:
    """
    Perform a single Google Custom Search Engine API query.
    
    Args:
        query: Search query string
        api_key: Google API key
        cse_id: Custom Search Engine ID
        num_results: Number of results to fetch (max 10 per request)
    
    Returns:
        List of search results with title, link, snippet, and source
    """
    url = "https://www.googleapis.com/customsearch/v1"
    params = {
        'key': api_key,
        'cx': cse_id,
        'q': query,
        'num': min(num_results, 10)  # API max is 10 per request
    }
    
    try:
        response = requests.get(url, params=params, timeout=10)
        
        # Handle rate limiting
        if response.status_code == 429:
            print(f"Rate limit hit for query: {query}")
            time.sleep(2)
            return []
        
        # Handle quota exhaustion
        if response.status_code == 403:
            print(f"API quota exhausted or access forbidden")
            return []
        
        # Handle other errors
        if response.status_code != 200:
            print(f"Error {response.status_code} for query: {query}")
            return []
        
        data = response.json()
        
        # Extract results
        results = []
        if 'items' in data:
            for item in data['items']:
                link = item.get('link', '')
                snippet = item.get('snippet', '')
                
                # Truncate snippet to reasonable length
                if len(snippet) > 250:
                    snippet = snippet[:247] + '...'
                
                result = {
                    'title': item.get('title', 'No title'),
                    'link': link,
                    'snippet': snippet,
                    'source': get_domain_from_url(link)
                }
                results.append(result)
        
        return results
    
    except requests.exceptions.Timeout:
        print(f"Timeout for query: {query}")
        return []
    except requests.exceptions.RequestException as e:
        print(f"Request error for query '{query}': {str(e)}")
        return []
    except json.JSONDecodeError:
        print(f"Invalid JSON response for query: {query}")
        return []
    except Exception as e:
        print(f"Unexpected error for query '{query}': {str(e)}")
        return []


def deduplicate_results(results: List[Dict]) -> List[Dict]:
    """
    Remove duplicate results based on URL.
    Prefer authoritative sources when duplicates exist.
    """
    seen_urls = {}
    
    for result in results:
        url = result['link']
        if url not in seen_urls:
            seen_urls[url] = result
        else:
            # If current result is from authoritative domain, replace existing
            current_domain = result['source']
            existing_domain = seen_urls[url]['source']
            
            if is_authoritative_domain(current_domain) and not is_authoritative_domain(existing_domain):
                seen_urls[url] = result
    
    return list(seen_urls.values())


def prioritize_results(results: List[Dict]) -> List[Dict]:
    """Sort results by prioritizing authoritative domains."""
    def sort_key(result: Dict) -> tuple:
        # Return tuple: (is_not_authoritative, original_index)
        # This keeps authoritative sources first while maintaining relative order
        is_auth = is_authoritative_domain(result['source'])
        return (not is_auth, results.index(result))
    
    return sorted(results, key=sort_key)


def run_deep_dive(topic: str, api_key: Optional[str] = None, cse_id: Optional[str] = None, 
                  results_per_query: int = 8) -> Dict:
    """
    Perform deep research on a topic using multiple targeted Google searches.
    
    Args:
        topic: The topic to research
        api_key: Google API key (reads from GOOGLE_API_KEY env var if not provided)
        cse_id: Custom Search Engine ID (reads from GOOGLE_CSE_ID env var if not provided)
        results_per_query: Number of results to fetch per query
    
    Returns:
        Dictionary with topic, queries, and structured results
    """
    # Read credentials from environment if not provided
    if api_key is None:
        api_key = os.environ.get('GOOGLE_API_KEY')
    if cse_id is None:
        cse_id = os.environ.get('GOOGLE_CSE_ID')
    
    if not api_key or not cse_id:
        raise ValueError("API key and CSE ID must be provided or set in environment variables")
    
    # Define search variations for comprehensive research
    search_variations = [
        f"{topic} overview",
        f"{topic} explained",
        f"{topic} examples",
        f"{topic} applications",
        f"{topic} advantages disadvantages",
        f"what is {topic}",
        f"{topic} tutorial"
    ]
    
    all_queries = []
    total_results = 0
    
    print(f"Starting deep dive research on: {topic}")
    
    for search_query in search_variations:
        print(f"Searching: {search_query}")
        
        # Perform search with retry logic
        max_retries = 2
        results = []
        
        for attempt in range(max_retries + 1):
            results = search_google(search_query, api_key, cse_id, results_per_query)
            
            if results or attempt == max_retries:
                break
            
            # Wait before retry
            time.sleep(1)
        
        if results:
            # Deduplicate within this query's results
            results = deduplicate_results(results)
            # Prioritize authoritative sources
            results = prioritize_results(results)
            
            query_data = {
                'query': search_query,
                'results': results
            }
            all_queries.append(query_data)
            total_results += len(results)
        
        # Small delay to avoid hitting rate limits
        time.sleep(0.5)
    
    # Global deduplication across all queries
    all_results = []
    for query_data in all_queries:
        all_results.extend(query_data['results'])
    
    deduplicated_all = deduplicate_results(all_results)
    
    # Rebuild queries with deduplicated results
    seen_urls = set()
    final_queries = []
    
    for query_data in all_queries:
        filtered_results = []
        for result in query_data['results']:
            if result['link'] not in seen_urls:
                filtered_results.append(result)
                seen_urls.add(result['link'])
        
        if filtered_results:
            final_queries.append({
                'query': query_data['query'],
                'results': filtered_results
            })
    
    output = {
        'topic': topic,
        'queries': final_queries
    }
    
    unique_results = len(seen_urls)
    print(f"Fetched {unique_results} unique results across {len(final_queries)} queries")
    
    return output


def save_results(data: Dict, output_file: str = "deepdive.json") -> None:
    """
    Save research results to JSON file with clean formatting.
    
    Args:
        data: Dictionary containing research results
        output_file: Output filename (default: deepdive.json)
    """
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"Results saved to {output_file}")
    except IOError as e:
        print(f"Error saving results to {output_file}: {str(e)}")
        raise
    except Exception as e:
        print(f"Unexpected error saving results: {str(e)}")
        raise


def main():
    """Main entry point for the deep dive research tool."""
    import sys
    
    # Check for topic argument
    if len(sys.argv) < 2:
        print("Usage: python deepdive.py <topic>")
        print("Example: python deepdive.py 'machine learning'")
        sys.exit(1)
    
    topic = ' '.join(sys.argv[1:])
    
    try:
        # Perform deep dive research
        results = run_deep_dive(topic)
        
        # Save results to JSON
        save_results(results)
        
    except ValueError as e:
        print(f"Configuration error: {str(e)}")
        print("Make sure GOOGLE_API_KEY and GOOGLE_CSE_ID environment variables are set")
        sys.exit(1)
    except Exception as e:
        print(f"Error during deep dive: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()

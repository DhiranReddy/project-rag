"""
URL-based document loader for the RAG system.
Fetches documents from remote URLs (GitHub, Google Drive, Dropbox, etc.) with caching.
"""

import os
import hashlib
import logging
import asyncio
from pathlib import Path
from typing import List, Dict, Any, Optional
from urllib.parse import urlparse
import aiohttp
import aiofiles
from datetime import datetime, timedelta

from .config import UnifiedRAGConfig

# Set up logging
logger = logging.getLogger(__name__)


class URLDocumentLoader:
    """Loads documents from remote URLs with local caching"""
    
    def __init__(self, config: UnifiedRAGConfig):
        self.config = config
        self.cache_dir = Path(config.documents_folder) / "url_cache"
        self.cache_dir.mkdir(exist_ok=True)
        
        # URL mappings for different storage providers
        self.url_transformers = {
            'github.com': self._transform_github_url,
            'drive.google.com': self._transform_google_drive_url,
            'dropbox.com': self._transform_dropbox_url,
            'raw.githubusercontent.com': lambda url: url,  # Already raw
        }
    
    def _transform_github_url(self, url: str) -> str:
        """Transform GitHub URL to raw content URL"""
        if 'raw.githubusercontent.com' in url:
            return url
        
        # Transform github.com/user/repo/blob/branch/file to raw.githubusercontent.com/user/repo/branch/file
        if '/blob/' in url:
            url = url.replace('github.com', 'raw.githubusercontent.com')
            url = url.replace('/blob/', '/')
        
        return url
    
    def _transform_google_drive_url(self, url: str) -> str:
        """Transform Google Drive sharing URL to direct download URL"""
        if '/file/d/' in url:
            file_id = url.split('/file/d/')[1].split('/')[0]
            return f"https://drive.google.com/uc?export=download&id={file_id}"
        return url
    
    def _transform_dropbox_url(self, url: str) -> str:
        """Transform Dropbox sharing URL to direct download URL"""
        if 'dropbox.com' in url and '?dl=0' in url:
            return url.replace('?dl=0', '?dl=1')
        return url
    
    def _get_cache_path(self, url: str) -> Path:
        """Get local cache path for URL"""
        url_hash = hashlib.md5(url.encode()).hexdigest()
        parsed = urlparse(url)
        filename = Path(parsed.path).name or "document"
        if not Path(filename).suffix:
            filename += ".txt"  # Default extension
        
        return self.cache_dir / f"{url_hash}_{filename}"
    
    def _is_cache_valid(self, cache_path: Path, max_age_hours: int = 24) -> bool:
        """Check if cached file is still valid"""
        if not cache_path.exists():
            return False
        
        file_age = datetime.now() - datetime.fromtimestamp(cache_path.stat().st_mtime)
        return file_age < timedelta(hours=max_age_hours)
    
    async def download_document(self, url: str, force_refresh: bool = False) -> Optional[str]:
        """Download document from URL with caching"""
        try:
            # Transform URL to direct download link
            domain = urlparse(url).netloc
            transformer = self.url_transformers.get(domain)
            if transformer:
                url = transformer(url)
            
            cache_path = self._get_cache_path(url)
            
            # Use cache if valid and not forcing refresh
            if not force_refresh and self._is_cache_valid(cache_path):
                logger.info(f"Using cached version of {url}")
                async with aiofiles.open(cache_path, 'r', encoding='utf-8') as f:
                    return await f.read()
            
            # Download from URL
            logger.info(f"Downloading document from {url}")
            
            async with aiohttp.ClientSession() as session:
                async with session.get(url) as response:
                    if response.status == 200:
                        content = await response.text()
                        
                        # Cache the content
                        async with aiofiles.open(cache_path, 'w', encoding='utf-8') as f:
                            await f.write(content)
                        
                        logger.info(f"Successfully downloaded and cached {url}")
                        return content
                    else:
                        logger.error(f"Failed to download {url}: HTTP {response.status}")
                        return None
                        
        except Exception as e:
            logger.error(f"Error downloading document from {url}: {e}")
            
            # Try to use stale cache as fallback
            cache_path = self._get_cache_path(url)
            if cache_path.exists():
                logger.info(f"Using stale cache for {url}")
                async with aiofiles.open(cache_path, 'r', encoding='utf-8') as f:
                    return await f.read()
            
            return None
    
    async def load_documents_from_urls(self, urls: List[str], force_refresh: bool = False) -> List[Dict[str, Any]]:
        """Load multiple documents from URLs concurrently"""
        logger.info(f"Loading {len(urls)} documents from URLs")
        
        # Download all documents concurrently
        download_tasks = [
            self.download_document(url, force_refresh) 
            for url in urls
        ]
        
        contents = await asyncio.gather(*download_tasks, return_exceptions=True)
        
        # Process results
        documents = []
        for url, content in zip(urls, contents):
            if isinstance(content, Exception):
                logger.error(f"Failed to load {url}: {content}")
                documents.append({
                    "url": url,
                    "content": "",
                    "status": "error",
                    "error": str(content),
                    "filename": Path(urlparse(url).path).name or "unknown"
                })
            elif content:
                documents.append({
                    "url": url,
                    "content": content,
                    "status": "success",
                    "filename": Path(urlparse(url).path).name or "document",
                    "size": len(content),
                    "cached_path": str(self._get_cache_path(url))
                })
            else:
                documents.append({
                    "url": url,
                    "content": "",
                    "status": "error",
                    "error": "Empty content or download failed",
                    "filename": Path(urlparse(url).path).name or "unknown"
                })
        
        successful = [doc for doc in documents if doc["status"] == "success"]
        logger.info(f"Successfully loaded {len(successful)}/{len(urls)} documents")
        
        return documents
    
    def get_cached_documents(self) -> List[Dict[str, Any]]:
        """Get list of cached documents"""
        cached_docs = []
        
        for cache_file in self.cache_dir.glob("*"):
            if cache_file.is_file():
                stat = cache_file.stat()
                cached_docs.append({
                    "filename": cache_file.name,
                    "size": stat.st_size,
                    "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(),
                    "path": str(cache_file),
                    "is_valid": self._is_cache_valid(cache_file)
                })
        
        return cached_docs
    
    def clear_cache(self, older_than_hours: Optional[int] = None) -> int:
        """Clear cache files, optionally only older files"""
        cleared_count = 0
        
        for cache_file in self.cache_dir.glob("*"):
            if cache_file.is_file():
                should_clear = True
                
                if older_than_hours:
                    file_age = datetime.now() - datetime.fromtimestamp(cache_file.stat().st_mtime)
                    should_clear = file_age > timedelta(hours=older_than_hours)
                
                if should_clear:
                    cache_file.unlink()
                    cleared_count += 1
        
        logger.info(f"Cleared {cleared_count} cache files")
        return cleared_count


class GitHubDocumentManager:
    """Specialized manager for GitHub-based document storage"""
    
    def __init__(self, config: UnifiedRAGConfig):
        self.config = config
        self.github_token = os.getenv("GITHUB_TOKEN")  # Optional for private repos
        self.default_repo = os.getenv("GITHUB_DOCS_REPO", "DhiranReddy/project-rag")
        self.default_branch = os.getenv("GITHUB_DOCS_BRANCH", "main")
        self.docs_folder = os.getenv("GITHUB_DOCS_FOLDER", "documents")
    
    def get_github_raw_url(self, filename: str, repo: str = None, branch: str = None, folder: str = None) -> str:
        """Generate GitHub raw URL for a document"""
        repo = repo or self.default_repo
        branch = branch or self.default_branch
        folder = folder or self.docs_folder
        
        return f"https://raw.githubusercontent.com/{repo}/{branch}/{folder}/{filename}"
    
    def get_document_list_url(self, repo: str = None, branch: str = None, folder: str = None) -> str:
        """Get GitHub API URL to list documents in folder"""
        repo = repo or self.default_repo
        branch = branch or self.default_branch
        folder = folder or self.docs_folder
        
        return f"https://api.github.com/repos/{repo}/contents/{folder}?ref={branch}"
    
    async def list_github_documents(self, repo: str = None) -> List[Dict[str, Any]]:
        """List all documents in GitHub repository folder"""
        try:
            list_url = self.get_document_list_url(repo)
            
            headers = {}
            if self.github_token:
                headers["Authorization"] = f"token {self.github_token}"
            
            async with aiohttp.ClientSession() as session:
                async with session.get(list_url, headers=headers) as response:
                    if response.status == 200:
                        files = await response.json()
                        
                        document_files = []
                        for file_info in files:
                            if file_info.get("type") == "file":
                                # Filter for document files
                                name = file_info["name"]
                                if any(name.lower().endswith(ext) for ext in ['.txt', '.md', '.pdf', '.docx', '.csv', '.html']):
                                    document_files.append({
                                        "name": name,
                                        "download_url": file_info["download_url"],
                                        "size": file_info["size"],
                                        "sha": file_info["sha"],
                                        "url": file_info["html_url"]
                                    })
                        
                        return document_files
                    else:
                        logger.error(f"Failed to list GitHub documents: HTTP {response.status}")
                        return []
                        
        except Exception as e:
            logger.error(f"Error listing GitHub documents: {e}")
            return []
    
    def generate_document_urls(self, filenames: List[str], repo: str = None) -> List[str]:
        """Generate GitHub raw URLs for multiple documents"""
        return [self.get_github_raw_url(filename, repo) for filename in filenames]
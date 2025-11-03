import requests
from bs4 import BeautifulSoup
from pymongo import MongoClient
from datetime import datetime
import time

# ==========================================
# MongoDB
# ==========================================
client = MongoClient("mongodb://localhost:27017/")
db = client["crawler"]
collection = db["vnexpress_articles"]

# ==========================================
# lấy danh sách bài từ 1 chuyên mục
# ==========================================
def crawl_category(category_url):
    print(f"\n Crawling category: {category_url}")
    try:
        res = requests.get(category_url, timeout=10)
        res.raise_for_status()
    except Exception as e:
        print(f" error load page {category_url}: {e}")
        return

    soup = BeautifulSoup(res.text, "html.parser")

    articles = soup.find_all("article", class_="item-news")
    added = 0

    for a in articles:
        title_tag = a.find("h2", class_="title-news")
        desc_tag = a.find("p", class_="description")
        img_tag = a.find("img")
        link_tag = title_tag.find("a") if title_tag else None

        if not link_tag:
            continue

        title = link_tag.get_text(strip=True)
        url = link_tag.get("href")
        description = desc_tag.get_text(strip=True) if desc_tag else ""
        image = img_tag.get("src") if img_tag else ""

        if collection.find_one({"url": url}):
            continue

        doc = {
            "title": title,
            "url": url,
            "description": description,
            "image": image,
            "category": category_url.split("/")[-1],
            "created_at": datetime.now(),
        }

        collection.insert_one(doc)
        added += 1

    print(f" Done: {added} articles added from {category_url}")


# ==========================================
# Lấy nội dung chi tiết của bài báo
# ==========================================
def extract_article_text(url):
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")

 
        article = soup.find("article", class_="fck_detail")
        if not article:
            return ""

        paragraphs = [p.get_text(strip=True) for p in article.find_all("p", class_="Normal")]
        content = "\n".join(paragraphs)
        return content

    except Exception as e:
        print(f" error when crawl data {url}: {e}")
        return ""


# ==========================================
# Cập nhật nội dung chi tiết vào MongoDB
# ==========================================
def update_article_contents():
    print("\n start crawling...")
    articles = collection.find({"content": {"$exists": False}})

    count = 0
    for art in articles:
        url = art.get("url")
        if not url:
            continue

        print(f"   → Crawl: {url}")
        content = extract_article_text(url)
        if content:
            collection.update_one(
                {"_id": art["_id"]},
                {"$set": {"content": content, "updated_at": datetime.now()}},
            )
            count += 1
            print(f"       found {art['title'][:60]}...")
        else:
            print(f"       Not found: {url}")


        time.sleep(1)

    print(f"\n upadated {count} news.")


# ==========================================
# Crawler
# ==========================================
if __name__ == "__main__":

    categories = [
        "https://vnexpress.net/thoi-su/chinh-tri",
        "https://vnexpress.net/thoi-su/lao-dong-viec-lam",
        "https://vnexpress.net/thoi-su/giao-thong",
    ]

    for url in categories:
        crawl_category(url)

    update_article_contents()

    print("\n All Done!")

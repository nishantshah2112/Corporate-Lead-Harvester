import os
import re
import json
import time
import random
import asyncio
import logging
import pandas as pd
import requests
from urllib.parse import urljoin, urlparse
from playwright.async_api import async_playwright
from dotenv import load_dotenv

# Initialize environment
load_dotenv()

# Logger configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.FileHandler("scraper.log"), logging.StreamHandler()],
)
logger = logging.getLogger(__name__)

# Constants
API_KEY = os.getenv("GOOGLE_API_KEY")
OUTPUT_DIR = r"C:\NISHANT\Practice\Web Scraping\AI scraper website"
OUTPUT_FILE = "Corporate_Leads_Final.xlsx"
MODEL_NAME = "gemini-1.5-flash"
TIMEOUT_MS = 60000

if not API_KEY:
    logger.error("API Key missing. Please check your .env file.")
    exit(1)


class LeadHarvester:
    def __init__(self):
        self.output_path = os.path.join(OUTPUT_DIR, OUTPUT_FILE)
        self.dataset = []
        self.circuit_open = False  # Breaker for API limits

        if not os.path.exists(OUTPUT_DIR):
            os.makedirs(OUTPUT_DIR)

    async def _launch_browser(self, p):
        browser = await p.chromium.launch(headless=False)
        context = await browser.new_context(
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
            viewport={"width": 1920, "height": 1080},
            locale="en-US",
        )
        return browser, context

    def _parse_contacts(self, text):
        """Extracts email and phone using regex patterns."""
        data = {"emails": [], "phones": []}

        # RFC 5322 compliant regex for emails
        email_matches = re.findall(
            r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", text
        )
        junk_ext = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg")
        data["emails"] = list(
            set([e for e in email_matches if not e.lower().endswith(junk_ext)])
        )[:3]

        # Generic phone number extraction
        phone_matches = re.findall(
            r"(?:\+91[\-\s]?)?[6789]\d{9}|(?:\+?1[\-\s]?)?\(?\d{3}\)?[\-\s]?\d{3}[\-\s]?\d{4}",
            text,
        )
        data["phones"] = list(set(phone_matches))[:3]

        return data

    def _get_company_name(self, url, title):
        try:
            return urlparse(url).netloc.replace("www.", "").split(".")[0].capitalize()
        except:
            return "Unknown"

    def _enrich_with_llm(self, text_chunk, url):
        """Queries Gemini for structured data extraction."""
        if self.circuit_open:
            return None

        endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL_NAME}:generateContent?key={API_KEY}"

        payload = {
            "contents": [
                {
                    "parts": [
                        {
                            "text": f"Analyze text from {url}. Extract 'Business Name' and 'Industry'. Return JSON object only. Text: {text_chunk[:8000]}"
                        }
                    ]
                }
            ],
            "generationConfig": {"response_mime_type": "application/json"},
        }

        try:
            response = requests.post(
                endpoint,
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=15,
            )

            if response.status_code == 200:
                return json.loads(
                    response.json()["candidates"][0]["content"]["parts"][0]["text"]
                )
            elif response.status_code == 429:
                logger.warning("Quota exceeded. Switching to fallback mode.")
                self.circuit_open = True
                return None

        except Exception as e:
            logger.error(f"LLM Request failed: {str(e)}")

        return None

    async def scrape(self, urls):
        logger.info(f"Starting harvest on {len(urls)} targets.")

        async with async_playwright() as p:
            browser, context = await self._launch_browser(p)

            for url in urls:
                page = await context.new_page()
                record = {
                    "URL": url,
                    "Company": "N/A",
                    "Emails": "N/A",
                    "Phones": "N/A",
                    "Industry": "N/A",
                    "Status": "Init",
                }

                try:
                    logger.info(f"Processing: {url}")
                    await page.goto(
                        url, timeout=TIMEOUT_MS, wait_until="domcontentloaded"
                    )
                    await asyncio.sleep(random.uniform(2, 5))

                    raw_text = await page.inner_text("body")

                    # Heuristic navigation for Contact pages
                    try:
                        nav_elem = await page.query_selector(
                            "a[href*='contact'], a[href*='about'], a:has-text('Contact')"
                        )
                        if nav_elem:
                            href = await nav_elem.get_attribute("href")
                            if href:
                                target = urljoin(url, href)
                                logger.info(f" -> Navigating to: {target}")
                                await page.goto(
                                    target,
                                    timeout=TIMEOUT_MS,
                                    wait_until="domcontentloaded",
                                )
                                await asyncio.sleep(2)
                                raw_text += "\n" + await page.inner_text("body")
                    except Exception:
                        pass  # Soft fail on navigation

                    # Extract Data
                    contacts = self._parse_contacts(raw_text)
                    record["Emails"] = (
                        ", ".join(contacts["emails"]) if contacts["emails"] else "N/A"
                    )
                    record["Phones"] = (
                        ", ".join(contacts["phones"]) if contacts["phones"] else "N/A"
                    )

                    # LLM Enrichment
                    llm_data = self._enrich_with_llm(raw_text, url)
                    if llm_data:
                        record["Company"] = llm_data.get(
                            "Business Name", llm_data.get("business_name", "N/A")
                        )
                        record["Industry"] = llm_data.get(
                            "Industry", llm_data.get("industry", "N/A")
                        )
                    else:
                        record["Company"] = self._get_company_name(
                            url, await page.title()
                        )
                        record["Industry"] = "Auto-Extracted"

                    record["Status"] = "Success"
                    logger.info(f" -> Found: {record['Company']} | {record['Emails']}")

                except Exception as e:
                    logger.error(f"Error scraping {url}: {str(e)}")
                    record["Status"] = "Failed"
                    record["Company"] = self._get_company_name(url, "")

                finally:
                    await page.close()
                    self.dataset.append(record)
                    self._save_temp()
                    await asyncio.sleep(random.uniform(1, 3))

            await browser.close()
            logger.info("Harvest complete.")

    def _save_temp(self):
        try:
            pd.DataFrame(self.dataset).to_excel(self.output_path, index=False)
        except Exception as e:
            logger.error(f"Save failed: {e}")


if __name__ == "__main__":
    targets = [
        "https://www.amazon.in/",
        "https://www.flipkart.com/",
        "https://www.snapdeal.com/",
        "https://www.zeptonow.com/",
        "https://blinkit.com/",
        "https://www.swiggy.com/instamart",
        "https://www.myntra.com/",
        "https://www.instagram.com/",
        "https://www.facebook.com/",
        "https://www.canva.com/",
        "https://www.divyabhaskar.co.in/",
        "https://www.fiverr.com/",
        "https://www.upwork.com/",
        "https://www.investorgain.com/",
        "https://www.jainmatrimony.com/",
        "https://www.shaadi.com/",
        "https://www.jiomart.com/",
        "https://www.linkedin.com/",
        "https://www.netflix.com/",
        "https://porter.in/",
        "https://testbook.com/skill-academy",
        "https://www.zomato.com/",
    ]

    harvester = LeadHarvester()
    asyncio.run(harvester.scrape(targets))

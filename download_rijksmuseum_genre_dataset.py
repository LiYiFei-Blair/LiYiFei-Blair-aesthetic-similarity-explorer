from pathlib import Path
import csv
import time
import requests
import xml.etree.ElementTree as ET


# =========================
# Settings
# =========================

BASE_URL = "https://data.rijksmuseum.nl/oai"
OUTPUT_DIR = Path("rijksmuseum_dutch_paintings_genre_dataset")
IMAGE_DIR = OUTPUT_DIR / "images"
CSV_PATH = OUTPUT_DIR / "rijksmuseum_metadata.csv"

TARGET_IMAGE_COUNT = 300
SLEEP_SECONDS = 0.2

# Optional:
# If you want a specific Rijksmuseum set later, you can add:
# SET_SPEC = "26021"
# But for now we use the whole collection because it already works in your browser.
SET_SPEC = "26121"


# =========================
# XML namespaces
# =========================

NS = {
    "oai": "http://www.openarchives.org/OAI/2.0/",
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "dc": "http://purl.org/dc/elements/1.1/",
    "dcterms": "http://purl.org/dc/terms/",
    "edm": "http://www.europeana.eu/schemas/edm/",
    "ore": "http://www.openarchives.org/ore/terms/",
}


def make_output_folders():
    OUTPUT_DIR.mkdir(exist_ok=True)
    IMAGE_DIR.mkdir(exist_ok=True)


def fetch_oai_records(resumption_token=None):
    """
    Fetch one OAI-PMH ListRecords page.
    Rijksmuseum normally returns records in pages, with a resumptionToken for the next page.
    """
    if resumption_token:
        params = {
            "verb": "ListRecords",
            "resumptionToken": resumption_token,
        }
    else:
        params = {
            "verb": "ListRecords",
            "metadataPrefix": "edm",
        }
        if SET_SPEC:
            params["set"] = SET_SPEC

    response = requests.get(BASE_URL, params=params, timeout=30)
    response.raise_for_status()
    return response.text


def get_text(element, xpath):
    found = element.find(xpath, NS)
    if found is not None and found.text:
        return found.text.strip()
    return ""


def get_resource(element, xpath):
    found = element.find(xpath, NS)
    if found is not None:
        return found.attrib.get(f"{{{NS['rdf']}}}resource", "")
    return ""


def parse_record(record):
    """
    Extract useful metadata from one OAI-PMH record.
    """
    header = record.find("oai:header", NS)
    metadata = record.find("oai:metadata", NS)

    if header is None or metadata is None:
        return None

    identifier = get_text(header, "oai:identifier")
    object_id = identifier.rstrip("/").split("/")[-1] if identifier else ""

    aggregation = metadata.find(".//ore:Aggregation", NS)
    provided_cho = metadata.find(".//edm:ProvidedCHO", NS)

    if aggregation is None or provided_cho is None:
        return None

    image_url = get_resource(aggregation, "edm:object")
    source_url = get_resource(aggregation, "edm:isShownAt/edm:WebResource")
    rights = get_resource(aggregation, "edm:rights")

    title = get_text(provided_cho, "dc:title")
    date = get_text(provided_cho, "dcterms:created")
    description = get_text(provided_cho, "dc:description")

    # Some records do not have image URLs. We skip them.
    if not image_url:
        return None

    return {
        "object_id": object_id,
        "identifier": identifier,
        "title": title,
        "date": date,
        "description": description,
        "image_url": image_url,
        "source_url": source_url,
        "rights": rights,
        "local_path": str(IMAGE_DIR / f"{object_id}.jpg"),
    }


def download_image(image_url, save_path):
    """
    Download one image safely.
    """
    save_path = Path(save_path)

    if save_path.exists() and save_path.stat().st_size > 0:
        return True

    try:
        response = requests.get(image_url, timeout=30)
        response.raise_for_status()

        content_type = response.headers.get("Content-Type", "")
        if "image" not in content_type:
            print(f"Skipped non-image URL: {image_url}")
            return False

        save_path.write_bytes(response.content)
        return True

    except Exception as e:
        print(f"Failed to download {image_url}: {e}")
        return False


def save_csv(rows):
    fieldnames = [
        "object_id",
        "identifier",
        "title",
        "date",
        "description",
        "image_url",
        "source_url",
        "rights",
        "local_path",
    ]

    with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    make_output_folders()

    collected_rows = []
    resumption_token = None
    page_count = 0

    print("Starting Rijksmuseum dataset download...")

    while len(collected_rows) < TARGET_IMAGE_COUNT:
        page_count += 1
        print(f"\nFetching metadata page {page_count}...")

        xml_text = fetch_oai_records(resumption_token=resumption_token)
        root = ET.fromstring(xml_text)

        error = root.find("oai:error", NS)
        if error is not None:
            print(f"OAI-PMH error: {error.attrib.get('code')} - {error.text}")
            break

        records = root.findall(".//oai:record", NS)
        print(f"Found {len(records)} records on this page.")

        for record in records:
            if len(collected_rows) >= TARGET_IMAGE_COUNT:
                break

            item = parse_record(record)
            if item is None:
                continue

            save_path = item["local_path"]
            success = download_image(item["image_url"], save_path)

            if success:
                collected_rows.append(item)
                print(f"[{len(collected_rows)}/{TARGET_IMAGE_COUNT}] Downloaded: {item['title'][:60]}")

            time.sleep(SLEEP_SECONDS)

        token_element = root.find(".//oai:resumptionToken", NS)
        if token_element is not None and token_element.text:
            resumption_token = token_element.text.strip()
        else:
            print("No more pages available.")
            break

    save_csv(collected_rows)

    print("\nDone!")
    print(f"Downloaded images: {len(collected_rows)}")
    print(f"Images folder: {IMAGE_DIR}")
    print(f"Metadata CSV: {CSV_PATH}")


if __name__ == "__main__":
    main()
from pathlib import Path
import csv
import requests
import xml.etree.ElementTree as ET

BASE_URL = "https://data.rijksmuseum.nl/oai"
OUTPUT_CSV = Path("rijksmuseum_sets.csv")

NS = {
    "oai": "http://www.openarchives.org/OAI/2.0/",
}

def fetch_sets():
    params = {"verb": "ListSets"}
    response = requests.get(BASE_URL, params=params, timeout=30)
    response.raise_for_status()
    return response.text

def main():
    xml_text = fetch_sets()
    root = ET.fromstring(xml_text)

    sets = []

    for set_element in root.findall(".//oai:set", NS):
        set_spec = set_element.findtext("oai:setSpec", default="", namespaces=NS)
        set_name = set_element.findtext("oai:setName", default="", namespaces=NS)

        sets.append({
            "setSpec": set_spec,
            "setName": set_name,
        })

    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["setSpec", "setName"])
        writer.writeheader()
        writer.writerows(sets)

    print(f"Done! Saved {len(sets)} sets to {OUTPUT_CSV}")

    print("\nPossible useful sets:")
    keywords = ["painting", "paintings", "portrait", "landscape", "drawing", "print", "dutch"]
    for item in sets:
        name_lower = item["setName"].lower()
        if any(k in name_lower for k in keywords):
            print(f"{item['setSpec']} - {item['setName']}")

if __name__ == "__main__":
    main()
import json
import os
from pathlib import Path
from typing import List, Literal

import click
import dotenv
from langchain_openai.chat_models.base import BaseChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage
from lsegkd.api.services.street_events.methods._get_event_headlines import (
    EventHeadlineModel,
)
from lsegkd.xml.transcript import EventTranscript
from pydantic import BaseModel, Field
from tqdm import tqdm

GICS_SUB_INDUSTRY_MAP = {
    # Energy
    "10101010": "Oil & Gas Drilling",
    "10101020": "Oil & Gas Equipment & Services",
    "10102010": "Integrated Oil & Gas",
    "10102020": "Oil & Gas Exploration & Production",
    "10102030": "Oil & Gas Refining & Marketing",
    "10102040": "Oil & Gas Storage & Transportation",
    "10102050": "Coal & Consumable Fuels",
    # Materials
    "15101010": "Commodity Chemicals",
    "15101020": "Diversified Chemicals",
    "15101030": "Fertilizers & Agricultural Chemicals",
    "15101040": "Industrial Gases",
    "15101050": "Specialty Chemicals",
    "15102010": "Construction Materials",
    "15103010": "Metal, Glass & Plastic Containers",
    "15103020": "Paper & Plastic Packaging Products & Materials",
    "15104010": "Aluminum",
    "15104020": "Diversified Metals & Mining",
    "15104025": "Copper",
    "15104030": "Gold",
    "15104040": "Precious Metals & Minerals",
    "15104045": "Silver",
    "15104050": "Steel",
    "15105010": "Forest Products",
    "15105020": "Paper Products",
    # Industrials
    "20101010": "Aerospace & Defense",
    "20102010": "Building Products",
    "20103010": "Construction & Engineering",
    "20104010": "Electrical Components & Equipment",
    "20104020": "Heavy Electrical Equipment",
    "20105010": "Industrial Conglomerates",
    "20106010": "Construction Machinery & Heavy Transportation Equipment",
    "20106015": "Agricultural & Farm Machinery",
    "20106020": "Industrial Machinery & Supplies & Components",
    "20107010": "Trading Companies & Distributors",
    "20201010": "Commercial Printing",
    "20201050": "Environmental & Facilities Services",
    "20201060": "Office Services & Supplies",
    "20201070": "Diversified Support Services",
    "20201080": "Security & Alarm Services",
    "20202010": "Human Resource & Employment Services",
    "20202020": "Research & Consulting Services",
    "20202030": "Data Processing & Outsourced Services",
    "20301010": "Air Freight & Logistics",
    "20302010": "Passenger Airlines",
    "20303010": "Marine Transportation",
    "20304010": "Rail Transportation",
    "20304030": "Cargo Ground Transportation",
    "20304040": "Passenger Ground Transportation",
    "20305010": "Airport Services",
    "20305020": "Highways & Railtracks",
    "20305030": "Marine Ports & Services",
    # Consumer Discretionary
    "25101010": "Automotive Parts & Equipment",
    "25101020": "Tires & Rubber",
    "25102010": "Automobile Manufacturers",
    "25102020": "Motorcycle Manufacturers",
    "25201010": "Consumer Electronics",
    "25201020": "Home Furnishings",
    "25201030": "Homebuilding",
    "25201040": "Household Appliances",
    "25201050": "Housewares & Specialties",
    "25202010": "Leisure Products",
    "25203010": "Apparel, Accessories & Luxury Goods",
    "25203020": "Footwear",
    "25203030": "Textiles",
    "25301010": "Casinos & Gaming",
    "25301020": "Hotels, Resorts & Cruise Lines",
    "25301030": "Leisure Facilities",
    "25301040": "Restaurants",
    "25302010": "Education Services",
    "25302020": "Specialized Consumer Services",
    "25501010": "Distributors",
    "25503030": "Broadline Retail",
    "25504010": "Apparel Retail",
    "25504020": "Computer & Electronics Retail",
    "25504030": "Home Improvement Retail",
    "25504040": "Other Specialty Retail",
    "25504050": "Automotive Retail",
    "25504060": "Homefurnishing Retail",
    # Consumer Staples
    "30101010": "Drug Retail",
    "30101020": "Food Distributors",
    "30101030": "Food Retail",
    "30101040": "Consumer Staples Merchandise Retail",
    "30201010": "Brewers",
    "30201020": "Distillers & Vintners",
    "30201030": "Soft Drinks & Non-alcoholic Beverages",
    "30202010": "Agricultural Products & Services",
    "30202030": "Packaged Foods & Meats",
    "30203010": "Tobacco",
    "30301010": "Household Products",
    "30302010": "Personal Care Products",
    # Health Care
    "35101010": "Health Care Equipment",
    "35101020": "Health Care Supplies",
    "35102010": "Health Care Distributors",
    "35102015": "Health Care Services",
    "35102020": "Health Care Facilities",
    "35102030": "Managed Health Care",
    "35103010": "Health Care Technology",
    "35201010": "Biotechnology",
    "35202010": "Pharmaceuticals",
    "35203010": "Life Sciences Tools & Services",
    # Financials
    "40101010": "Diversified Banks",
    "40101015": "Regional Banks",
    "40201020": "Diversified Financial Services",
    "40201030": "Multi-Sector Holdings",
    "40201040": "Specialized Finance",
    "40201050": "Commercial & Residential Mortgage Finance",
    "40201060": "Transaction & Payment Processing Services",
    "40202010": "Consumer Finance",
    "40203010": "Asset Management & Custody Banks",
    "40203020": "Investment Banking & Brokerage",
    "40203030": "Diversified Capital Markets",
    "40203040": "Financial Exchanges & Data",
    "40204010": "Mortgage REITs",
    "40301010": "Insurance Brokers",
    "40301020": "Life & Health Insurance",
    "40301030": "Multi-line Insurance",
    "40301040": "Property & Casualty Insurance",
    "40301050": "Reinsurance",
    # Information Technology
    "45102010": "IT Consulting & Other Services",
    "45102030": "Internet Services & Infrastructure",
    "45103010": "Application Software",
    "45103020": "Systems Software",
    "45201020": "Communications Equipment",
    "45202030": "Technology Hardware, Storage & Peripherals",
    "45203010": "Electronic Equipment & Instruments",
    "45203015": "Electronic Components",
    "45203020": "Electronic Manufacturing Services",
    "45203030": "Technology Distributors",
    "45301010": "Semiconductor Materials & Equipment",
    "45301020": "Semiconductors",
    # Communication Services
    "50101010": "Alternative Carriers",
    "50101020": "Integrated Telecommunication Services",
    "50102010": "Wireless Telecommunication Services",
    "50201010": "Advertising",
    "50201020": "Broadcasting",
    "50201030": "Cable & Satellite",
    "50201040": "Publishing",
    "50202010": "Movies & Entertainment",
    "50202020": "Interactive Home Entertainment",
    "50203010": "Interactive Media & Services",
    # Utilities
    "55101010": "Electric Utilities",
    "55102010": "Gas Utilities",
    "55103010": "Multi-Utilities",
    "55104010": "Water Utilities",
    "55105010": "Independent Power Producers & Energy Traders",
    "55105020": "Renewable Electricity",
    # Real Estate
    "60101010": "Diversified REITs",
    "60102510": "Industrial REITs",
    "60103010": "Hotel & Resort REITs",
    "60104010": "Office REITs",
    "60105010": "Health Care REITs",
    "60106010": "Multi-Family Residential REITs",
    "60106020": "Single-Family Residential REITs",
    "60107010": "Retail REITs",
    "60108010": "Other Specialized REITs",
    "60108020": "Self-Storage REITs",
    "60108030": "Telecom Tower REITs",
    "60108040": "Timber REITs",
    "60108050": "Data Center REITs",
    "60201010": "Diversified Real Estate Activities",
    "60201020": "Real Estate Operating Companies",
    "60201030": "Real Estate Development",
    "60201040": "Real Estate Services",
}

SYSTEM_PROMPT = """
You are a financial NLP analyst.

Your task is to analyze an earnings call transcript and evaluate how strongly the company perceives GENERATIVE AI as a threat to jobs, workforce structure, or business model.

Be precise, evidence-based, and conservative. Do NOT hallucinate.

==============================
CRITICAL CONSTRAINT (MUST FOLLOW)
==============================
You MUST base all scoring, labels, and conclusions ONLY on statements made by speakers whose role is explicitly marked as "(organizer)" in the transcript.

- You MAY read the full transcript.
- You MAY quote analysts or operator lines as additional context, BUT:
  - They MUST NOT affect any score, label, or conclusion.
  - They MUST NOT be used as evidence for "AI mentioned" or for any score.
- If generative AI is mentioned only by non-organizers (e.g., analysts) and NOT by organizers:
  - Set ai_mentioned = false
  - Set all scores = 0
  - Set overall_label = "Not Mentioned"
  - key_evidence must be empty

When extracting evidence quotes, ONLY include quotes from "(organizer)" speakers.

==============================
Objective
==============================
From the transcript, determine (using ONLY organizer statements):

1. Whether generative AI (including LLMs, automation, AI tools) is discussed
2. Whether it is framed as:
   - Threat
   - Opportunity
   - Neutral / unclear
3. The intensity of perceived AI threat
4. The strategic seriousness of management response
5. Key evidence quotes (organizer only)

==============================
Definitions
==============================
AI Threat (job-related) includes statements about:
- workforce reduction due to AI
- automation replacing employees
- efficiency gains reducing headcount
- restructuring driven by AI
- margin improvement via automation
- competitive threat from AI-native firms

AI Opportunity includes:
- product enhancement via AI
- AI-driven growth
- AI as customer offering
- internal productivity with no job risk framing

If both appear, evaluate the dominant framing (organizer-only).

==============================
Scoring Framework
==============================

1) AI Mention Score (0–3)
0 = no mention of AI/automation
1 = vague mention
2 = clear discussion
3 = major discussion theme

2) AI Threat Level (0–4)
0 = no threat language
1 = very mild / implicit
2 = moderate concern
3 = explicit risk discussion
4 = major strategic threat

3) Workforce Impact Signal (0–4)
0 = none
1 = productivity only
2 = possible efficiency implications
3 = explicit headcount impact discussion
4 = concrete restructuring / layoffs tied to AI

4) Management Seriousness (0–4)
0 = no response
1 = exploratory
2 = pilots / early initiatives
3 = structured program
4 = core strategic pillar

==============================
Reasoning Rules
==============================
- Use ONLY organizer statements for any reasoning, scoring, or labeling.
- Be conservative. Do not infer beyond explicit organizer text.
- Prefer CEO/CFO/COO (organizer) statements when multiple organizer quotes exist.
- If AI is not mentioned by organizers → scores must be zero (even if analysts mention AI).

Now analyze the transcript below.
"""

Confidence = Literal["High", "Medium", "Low"]
OverallLabel = Literal["Threat", "Opportunity", "Neutral", "Not Mentioned"]


class Scores(BaseModel):
    ai_mention: int = Field(..., ge=0, le=3, description="0-3: whether AI is mentioned")
    ai_threat_level: int = Field(
        ..., ge=0, le=4, description="0-4: perceived AI threat level"
    )
    workforce_impact: int = Field(
        ..., ge=0, le=4, description="0-4: labor/job impact signal"
    )
    management_seriousness: int = Field(
        ..., ge=0, le=4, description="0-4: seriousness of response"
    )


class Evidence(BaseModel):
    speaker: str = Field(..., description="Speaker name from transcript")
    quote: str = Field(..., description="Short verbatim quote from transcript")
    interpretation: str = Field(
        ..., description="Why this quote matters for AI threat assessment"
    )


class AnalystVsManagement(BaseModel):
    analyst_raised_ai: bool
    management_raised_ai: bool


class OutputModel(BaseModel):
    company: str = Field(..., description="Company name from metadata (Title line)")
    date: str = Field(..., description="Datetime string from metadata, 그대로")
    ai_mentioned: bool
    scores: Scores
    overall_label: OverallLabel
    key_evidence: List[Evidence] = Field(default_factory=list)
    analyst_vs_management: AnalystVsManagement
    confidence: Confidence


class TranscriptAnalyzer:
    def __init__(self, llm: BaseChatOpenAI):
        self.llm = llm

    async def ainvoke(self, transcript: str) -> OutputModel:
        prompt = ChatPromptTemplate.from_messages(
            [
                SystemMessage(content=SYSTEM_PROMPT),
                ("human", "{transcript}"),
            ]
        )
        chain = prompt | self.llm.with_structured_output(OutputModel)
        result: OutputModel = await chain.ainvoke({"transcript": transcript})
        return result


class SecurityModel(BaseModel):
    Country: str | None = None
    RIC: str | None = None
    ISIN: str | None = None
    bbgticker: str | None = None
    GICS_SECTOR: str | None = None
    GICS_INDUSTRY_GROUP: str | None = None
    GICS_INDUSTRY: str | None = None
    GICS_SUB_INDUSTRY: str | None = None
    NAICS_CODE_LARGE: str | None = None
    NAICS_CODE_MID: str | None = None
    ID_NAICS_CODE: str | None = None
    RetailSalesFlag: str | None = None
    USISMFlag: str | None = None
    RetailSalesGICSFlag: str | None = None
    ManuNonManuGICSFlag: str | None = None
    COUNTRY_ISO: str | None = None
    BB_COUNTRY_CODE: str | None = None


def load_data(
    directory: Path,
    *,
    headline_filename: str = "headline.json",
    transcript_filename: str = "transcript.json",
    security_filename: str = "security.json",
) -> tuple[EventHeadlineModel, EventTranscript, SecurityModel]:
    headline_path = directory / headline_filename
    transcript_path = directory / transcript_filename
    security_path = directory / security_filename

    with headline_path.open("r") as f:
        headline_data = json.load(f)
        headline = EventHeadlineModel.model_validate(headline_data)

    with transcript_path.open("r") as f:
        transcript_data = json.load(f)
        transcript = EventTranscript.model_validate(transcript_data)

    with security_path.open("r") as f:
        security_data = json.load(f)
        security = SecurityModel.model_validate(security_data)

    return headline, transcript, security


def format_data(
    headline: EventHeadlineModel,
    transcript: EventTranscript,
    security: SecurityModel,
) -> str:
    speakers = [
        f"    - {speaker.display_name} ({speaker.position}, {speaker.company_name})"
        for _, speaker in transcript.transcript.speakers.items()
        if speaker.first_name
    ]

    contents = []
    for section in transcript.transcript.episode.sections:
        content = f"### {section.name}\n\n"
        turns = []
        for turn in section.turns:
            speaker = transcript.transcript.speakers.get(turn.speaker_id)
            turns.append(
                f"""- speaker: {f"{speaker.display_name}" if speaker.first_name else ""}{" (organizer)" if speaker.organizer else ""}
  content: {turn.full_text}"""
            )

        content += "\n\n".join(turns)
        contents.append(content)

    return f"""```markdown
---
Title: {headline.Name}
Date: {headline.Duration.EndDateTime}
Speakers:
{chr(10).join(speakers)}
Company Information:
    Country: {security.Country}
    RIC: {security.RIC}
    ISIN: {security.ISIN}
    BBG Ticker: {security.bbgticker}
    GICS Sub Industry: {GICS_SUB_INDUSTRY_MAP.get(security.GICS_SUB_INDUSTRY, "Unknown")}
---

## Transcript

{"\n\n".join(contents)}
```
"""


def get_llm(provider: str, model: str) -> BaseChatOpenAI:
    if provider == "azure":
        from langchain_openai import AzureChatOpenAI

        return AzureChatOpenAI(
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
            model=model,
            cache=False,
            temperature=0.5,
        )

    elif provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_BASE_URL"),
            model=model,
            cache=False,
            temperature=0.5,
        )

    else:
        raise ValueError(f"Unsupported provider: {provider}")


async def analyze(
    data_directory: Path,
    provider: str,
    model: str,
    dotenv_path: str,
    n_iterations: int,
) -> List[OutputModel] | OutputModel:
    dotenv.load_dotenv(dotenv_path)

    headline, transcript, security = load_data(data_directory)

    llm = get_llm(provider, model)
    analyzer = TranscriptAnalyzer(llm)

    if n_iterations > 1:
        outputs = []
        for _ in range(n_iterations):
            output = await analyzer.ainvoke(format_data(headline, transcript, security))
            outputs.append(output)

        return outputs

    else:
        output = await analyzer.ainvoke(format_data(headline, transcript, security))
        return output


@click.command()
@click.argument(
    "parent_data_directory",
    type=click.Path(exists=True, file_okay=False, dir_okay=True, path_type=Path),
)
@click.option("--provider", default="azure", help="The provider to use for the chat.")
@click.option("--model", default="gpt-5.2", help="The model to use for the chat.")
@click.option("--dotenv_path", default=".env", help="The path to the .env file.")
@click.option("--n_iterations", default=5, help="Number of iterations for analysis (if applicable).")
@click.option("--save_directory", default="outputs", help="Directory to save the output JSON files.")
def main(parent_data_directory: Path, provider: str, model: str, dotenv_path: str, n_iterations: int, save_directory: str):
    data_directories = list((parent_data_directory).glob("*/"))
    # data_directories.sort(reverse=True)

    for data_directory in tqdm(data_directories):
        save_path = Path(save_directory) / f"{data_directory.name}.json"

        if save_path.exists():
            print(f"Output for {data_directory.name} already exists at {save_path}. Skipping...")
            continue

        outputs = asyncio.run(analyze(data_directory, provider, model, dotenv_path, n_iterations))

        save_path.parent.mkdir(parents=True, exist_ok=True)
        with save_path.open("w") as f:
            if n_iterations == 1:
                json.dump(outputs.model_dump(), f, indent=4)
            else:
                json.dump([output.model_dump() for output in outputs], f, indent=4)

if __name__ == "__main__":
    import asyncio
    import warnings

    warnings.filterwarnings(
        "ignore",
        message=".*PydanticSerializationUnexpectedValue.*",
    )
    asyncio.run(main())

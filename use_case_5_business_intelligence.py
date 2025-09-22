"""
Use Case 5: Business Intelligence & Analytics
Modellansatz: RAG + LLM für automatische Reports
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Optional, Any
import openai
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import TextLoader
from langchain.chains import RetrievalQA
from langchain.llms import OpenAI
import pandas as pd
import numpy as np
import json
import logging
from datetime import datetime, timedelta
from enum import Enum

app = FastAPI(title="Logistik KI - Business Intelligence & Analytics")

class ReportType(str, Enum):
    DAILY_SUMMARY = "daily_summary"
    WEEKLY_ANALYSIS = "weekly_analysis"
    MONTHLY_REPORT = "monthly_report"
    CUSTOM_ANALYSIS = "custom_analysis"
    KPI_DASHBOARD = "kpi_dashboard"

class ReportFormat(str, Enum):
    TEXT = "text"
    JSON = "json"
    MARKDOWN = "markdown"
    EXECUTIVE_SUMMARY = "executive_summary"

class BusinessReport(BaseModel):
    report_id: str
    report_type: ReportType
    title: str
    content: str
    format: ReportFormat
    generated_at: str
    data_period: Dict[str, str]  # start_date, end_date
    key_metrics: Dict[str, Any]
    insights: List[str]
    recommendations: List[str]
    confidence_score: float

class KPIMetrics(BaseModel):
    total_orders: int
    on_time_delivery_rate: float
    average_delivery_time: float
    customer_satisfaction: float
    driver_utilization: float
    fuel_efficiency: float
    route_optimization_score: float
    cost_per_delivery: float
    revenue: float
    profit_margin: float

class BusinessIntelligenceService:
    def __init__(self):
        self.openai_client = openai.OpenAI(api_key="your-openai-api-key")
        self.embeddings = OpenAIEmbeddings(openai_api_key="your-openai-api-key")
        self.llm = OpenAI(temperature=0.3, openai_api_key="your-openai-api-key")
        self.vectorstore = None
        self.qa_chain = None
        self._setup_rag_system()
    
    def _setup_rag_system(self):
        """RAG-System mit historischen Daten und Business-Kontext aufbauen"""
        # Beispiel: Historische Berichte, KPI-Definitionen, Business-Regeln
        business_documents = [
            "KPI Definition: On-Time Delivery Rate = (Pünktliche Lieferungen / Gesamte Lieferungen) * 100",
            "Benchmark: Branchenübliche On-Time Delivery Rate liegt bei 85-90%",
            "Kostenstruktur: Treibstoff 40%, Personal 35%, Fahrzeugwartung 15%, Sonstiges 10%",
            "Saisonale Muster: Q4 zeigt 25% höhere Nachfrage durch Weihnachtsgeschäft",
            "Kundenprioritäten: Pünktlichkeit 40%, Preis 30%, Service 20%, Nachhaltigkeit 10%",
            "Operative Ziele: 95% On-Time Delivery, <2h Durchschnittslieferzeit, 80% Fahrerauslastung",
            "Risikofaktoren: Wetter, Verkehr, Fahrzeugausfälle, Personalmangel",
            "Wachstumsstrategie: Automatisierung, Route-Optimierung, Kunden-Self-Service"
        ]
        
        # Dokumente in Chunks aufteilen
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        texts = text_splitter.create_documents(business_documents)
        
        # Vector Store erstellen
        self.vectorstore = Chroma.from_documents(
            documents=texts,
            embedding=self.embeddings
        )
        
        # QA Chain für RAG
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.vectorstore.as_retriever()
        )
    
    def calculate_kpis(self, data_period: Dict[str, str]) -> KPIMetrics:
        """Berechnet KPI-Metriken für den angegebenen Zeitraum"""
        # Hier würden echte Datenbankabfragen stattfinden
        # Beispiel-Daten für Demo-Zwecke
        
        start_date = datetime.fromisoformat(data_period["start_date"])
        end_date = datetime.fromisoformat(data_period["end_date"])
        days = (end_date - start_date).days
        
        # Simulierte KPI-Berechnungen
        total_orders = np.random.randint(100, 500) * days
        on_time_deliveries = int(total_orders * np.random.uniform(0.85, 0.95))
        on_time_delivery_rate = (on_time_deliveries / total_orders) * 100
        
        return KPIMetrics(
            total_orders=total_orders,
            on_time_delivery_rate=round(on_time_delivery_rate, 2),
            average_delivery_time=round(np.random.uniform(1.5, 3.5), 1),
            customer_satisfaction=round(np.random.uniform(4.0, 4.8), 1),
            driver_utilization=round(np.random.uniform(75, 90), 1),
            fuel_efficiency=round(np.random.uniform(8.5, 12.0), 1),
            route_optimization_score=round(np.random.uniform(0.7, 0.9), 2),
            cost_per_delivery=round(np.random.uniform(15, 25), 2),
            revenue=round(total_orders * np.random.uniform(50, 80), 2),
            profit_margin=round(np.random.uniform(0.12, 0.18), 3)
        )
    
    def generate_daily_summary(self, kpis: KPIMetrics, data_period: Dict[str, str]) -> BusinessReport:
        """Generiert täglichen Zusammenfassungsbericht"""
        
        # RAG: Kontext aus Business-Daten abrufen
        context_query = "Tägliche KPI-Benchmarks und operative Ziele"
        context = self.qa_chain.run(context_query)
        
        prompt = f"""
        Erstelle einen täglichen Geschäftsbericht für die Logistikplattform.
        
        Zeitraum: {data_period["start_date"]} bis {data_period["end_date"]}
        Kontext: {context}
        
        KPI-Daten:
        - Gesamte Aufträge: {kpis.total_orders}
        - Pünktlichkeitsrate: {kpis.on_time_delivery_rate}%
        - Durchschnittliche Lieferzeit: {kpis.average_delivery_time}h
        - Kundenzufriedenheit: {kpis.customer_satisfaction}/5
        - Fahrerauslastung: {kpis.driver_utilization}%
        - Kraftstoffeffizienz: {kpis.fuel_efficiency} L/100km
        - Routenoptimierung: {kpis.route_optimization_score}
        - Kosten pro Lieferung: €{kpis.cost_per_delivery}
        - Umsatz: €{kpis.revenue}
        - Gewinnmarge: {kpis.profit_margin*100:.1f}%
        
        Erstelle einen strukturierten Bericht mit:
        1. Executive Summary (2-3 Sätze)
        2. Wichtigste Erkenntnisse (3-5 Punkte)
        3. Performance-Bewertung (Stärken/Schwächen)
        4. Handlungsempfehlungen (3-4 konkrete Maßnahmen)
        5. Ausblick auf morgen
        
        Verwende eine professionelle, aber verständliche Sprache.
        """
        
        try:
            response = self.openai_client.chat.completions.create(
                model="gpt-4",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3
            )
            
            content = response.choices[0].message.content
            
            # Erkenntnisse und Empfehlungen extrahieren
            insights, recommendations = self._extract_insights_and_recommendations(content)
            
            return BusinessReport(
                report_id=f"daily_{datetime.now().strftime('%Y%m%d')}",
                report_type=ReportType.DAILY_SUMMARY,
                title=f"Täglicher Geschäftsbericht - {datetime.now().strftime('%d.%m.%Y')}",
                content=content,
                format=ReportFormat.TEXT,
                generated_at=datetime.now().isoformat(),
                data_period=data_period,
                key_metrics=kpis.dict(),
                insights=insights,
                recommendations=recommendations,
                confidence_score=0.85
            )
            
        except Exception as e:
            logging.error(f"Fehler bei Berichtserstellung: {e}")
            raise HTTPException(status_code=500, detail="Berichtserstellung fehlgeschlagen")
    
    def generate_weekly_analysis(self, kpis: KPIMetrics, data_period: Dict[str, str]) -> BusinessReport:
        """Generiert wöchentliche Analyse"""
        
        context_query = "Wöchentliche Trends und saisonale Muster in der Logistik"
        context = self.qa_chain.run(context_query)
        
        prompt = f"""
        Erstelle eine wöchentliche Geschäftsanalyse für die Logistikplattform.
        
        Zeitraum: {data_period["start_date"]} bis {data_period["end_date"]}
        Kontext: {context}
        
        Wöchentliche KPI-Daten:
        - Gesamte Aufträge: {kpis.total_orders}
        - Pünktlichkeitsrate: {kpis.on_time_delivery_rate}%
        - Durchschnittliche Lieferzeit: {kpis.average_delivery_time}h
        - Kundenzufriedenheit: {kpis.customer_satisfaction}/5
        - Fahrerauslastung: {kpis.driver_utilization}%
        - Kraftstoffeffizienz: {kpis.fuel_efficiency} L/100km
        - Routenoptimierung: {kpis.route_optimization_score}
        - Kosten pro Lieferung: €{kpis.cost_per_delivery}
        - Umsatz: €{kpis.revenue}
        - Gewinnmarge: {kpis.profit_margin*100:.1f}%
        
        Erstelle eine detaillierte Analyse mit:
        1. Wöchentliche Performance-Übersicht
        2. Trend-Analyse (vs. Vorwoche)
        3. Identifizierte Muster und Anomalien
        4. Kundenverhalten und Nachfrage-Trends
        5. Operative Effizienz-Bewertung
        6. Strategische Empfehlungen für nächste Woche
        7. Risikobewertung und Mitigationsmaßnahmen
        
        Verwende Charts und Visualisierungen in der Beschreibung.
        """
        
        try:
            response = self.openai_client.chat.completions.create(
                model="gpt-4",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3
            )
            
            content = response.choices[0].message.content
            insights, recommendations = self._extract_insights_and_recommendations(content)
            
            return BusinessReport(
                report_id=f"weekly_{datetime.now().strftime('%Y%m%d')}",
                report_type=ReportType.WEEKLY_ANALYSIS,
                title=f"Wöchentliche Geschäftsanalyse - KW {datetime.now().isocalendar()[1]}",
                content=content,
                format=ReportFormat.MARKDOWN,
                generated_at=datetime.now().isoformat(),
                data_period=data_period,
                key_metrics=kpis.dict(),
                insights=insights,
                recommendations=recommendations,
                confidence_score=0.88
            )
            
        except Exception as e:
            logging.error(f"Fehler bei wöchentlicher Analyse: {e}")
            raise HTTPException(status_code=500, detail="Analyse-Erstellung fehlgeschlagen")
    
    def generate_custom_analysis(self, query: str, kpis: KPIMetrics, data_period: Dict[str, str]) -> BusinessReport:
        """Generiert benutzerdefinierte Analyse basierend auf Query"""
        
        context_query = f"Business Intelligence Kontext für: {query}"
        context = self.qa_chain.run(context_query)
        
        prompt = f"""
        Als Business Intelligence Analyst, beantworte folgende Anfrage:
        
        Benutzeranfrage: {query}
        
        Zeitraum: {data_period["start_date"]} bis {data_period["end_date"]}
        Kontext: {context}
        
        Verfügbare KPI-Daten:
        - Gesamte Aufträge: {kpis.total_orders}
        - Pünktlichkeitsrate: {kpis.on_time_delivery_rate}%
        - Durchschnittliche Lieferzeit: {kpis.average_delivery_time}h
        - Kundenzufriedenheit: {kpis.customer_satisfaction}/5
        - Fahrerauslastung: {kpis.driver_utilization}%
        - Kraftstoffeffizienz: {kpis.fuel_efficiency} L/100km
        - Routenoptimierung: {kpis.route_optimization_score}
        - Kosten pro Lieferung: €{kpis.cost_per_delivery}
        - Umsatz: €{kpis.revenue}
        - Gewinnmarge: {kpis.profit_margin*100:.1f}%
        
        Erstelle eine detaillierte, datengetriebene Antwort mit:
        1. Direkte Beantwortung der Anfrage
        2. Relevante KPI-Analysen
        3. Datenbasierte Erkenntnisse
        4. Konkrete Handlungsempfehlungen
        5. Zusätzliche relevante Erkenntnisse
        
        Verwende eine professionelle, analytische Sprache.
        """
        
        try:
            response = self.openai_client.chat.completions.create(
                model="gpt-4",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3
            )
            
            content = response.choices[0].message.content
            insights, recommendations = self._extract_insights_and_recommendations(content)
            
            return BusinessReport(
                report_id=f"custom_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                report_type=ReportType.CUSTOM_ANALYSIS,
                title=f"Benutzerdefinierte Analyse: {query[:50]}...",
                content=content,
                format=ReportFormat.TEXT,
                generated_at=datetime.now().isoformat(),
                data_period=data_period,
                key_metrics=kpis.dict(),
                insights=insights,
                recommendations=recommendations,
                confidence_score=0.82
            )
            
        except Exception as e:
            logging.error(f"Fehler bei benutzerdefinierter Analyse: {e}")
            raise HTTPException(status_code=500, detail="Analyse-Erstellung fehlgeschlagen")
    
    def _extract_insights_and_recommendations(self, content: str) -> tuple[List[str], List[str]]:
        """Extrahiert Erkenntnisse und Empfehlungen aus Berichtsinhalt"""
        # Einfache Heuristik zur Extraktion
        lines = content.split('\n')
        insights = []
        recommendations = []
        
        for line in lines:
            line = line.strip()
            if any(keyword in line.lower() for keyword in ['erkenntnis', 'insight', 'trend', 'muster']):
                insights.append(line)
            elif any(keyword in line.lower() for keyword in ['empfehlung', 'maßnahme', 'action', 'sollte']):
                recommendations.append(line)
        
        return insights[:5], recommendations[:5]  # Maximal 5 pro Kategorie

# Service-Instanz
bi_service = BusinessIntelligenceService()

@app.post("/generate-report", response_model=BusinessReport)
async def generate_report(
    report_type: ReportType,
    data_period: Dict[str, str],
    custom_query: Optional[str] = None
):
    """API-Endpoint für Berichtserstellung"""
    
    # KPI-Metriken berechnen
    kpis = bi_service.calculate_kpis(data_period)
    
    # Bericht basierend auf Typ generieren
    if report_type == ReportType.DAILY_SUMMARY:
        return bi_service.generate_daily_summary(kpis, data_period)
    elif report_type == ReportType.WEEKLY_ANALYSIS:
        return bi_service.generate_weekly_analysis(kpis, data_period)
    elif report_type == ReportType.CUSTOM_ANALYSIS:
        if not custom_query:
            raise HTTPException(status_code=400, detail="Custom Query erforderlich für benutzerdefinierte Analyse")
        return bi_service.generate_custom_analysis(custom_query, kpis, data_period)
    else:
        raise HTTPException(status_code=400, detail="Nicht unterstützter Berichtstyp")

@app.get("/kpis", response_model=KPIMetrics)
async def get_kpis(data_period: Dict[str, str]):
    """API-Endpoint für KPI-Abfrage"""
    return bi_service.calculate_kpis(data_period)

@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "business-intelligence"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8005)

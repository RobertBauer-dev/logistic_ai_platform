"""
Use Case 1: Auftragsannahme & Kundenkommunikation
Modellansatz: LLM + RAG (Retrieval Augmented Generation)
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Optional
import openai
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import TextLoader
from langchain.chains import RetrievalQA
from langchain.llms import OpenAI
import json
import logging

# Konfiguration
OPENAI_API_KEY = "your-openai-api-key"
EMBEDDING_MODEL = "text-embedding-ada-002"
LLM_MODEL = "gpt-4"

app = FastAPI(title="Logistik KI - Auftragsannahme")

class CustomerRequest(BaseModel):
    message: str
    customer_id: Optional[str] = None
    timestamp: Optional[str] = None

class TransportOrder(BaseModel):
    pickup_address: str
    delivery_address: str
    cargo_type: str
    weight: Optional[float] = None
    volume: Optional[float] = None
    pickup_date: str
    delivery_date: str
    special_requirements: List[str] = []
    priority: str = "normal"
    customer_id: str

class OrderProcessingService:
    def __init__(self):
        self.embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)
        self.llm = OpenAI(temperature=0, openai_api_key=OPENAI_API_KEY)
        self.vectorstore = None
        self.qa_chain = None
        self._setup_rag_system()
    
    def _setup_rag_system(self):
        """RAG-System mit Unternehmensdaten aufbauen"""
        # Beispiel: Lade historische Aufträge, Kundeninfos, SLA-Regeln
        documents = [
            "Kunde ACME Corp: Bevorzugte Abholzeiten 8-10 Uhr, Express-Service verfügbar",
            "Standard-SLA: Lieferung innerhalb 24h für Express, 48h für Standard",
            "Gefahrgut: ADR-Zertifizierung erforderlich, spezielle Fahrzeuge",
            "Kühltransport: Temperaturbereich -18°C bis +4°C, Kühlkette dokumentieren"
        ]
        
        # Dokumente in Chunks aufteilen
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        texts = text_splitter.create_documents(documents)
        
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
    
    def process_customer_request(self, request: CustomerRequest) -> TransportOrder:
        """Kundenanfrage in strukturierten Transportauftrag umwandeln"""
        
        # RAG: Kontext aus Unternehmensdaten abrufen
        context_query = f"Kunde {request.customer_id}: Bevorzugungen und SLA-Regeln"
        context = self.qa_chain.run(context_query)
        
        # LLM-Prompt für Strukturierung
        prompt = f"""
        Konvertiere die folgende Kundenanfrage in einen strukturierten Transportauftrag.
        
        Kundenanfrage: {request.message}
        Kontext: {context}
        
        Extrahiere folgende Informationen:
        - Abholadresse
        - Lieferadresse  
        - Frachttyp
        - Gewicht/Volumen (falls erwähnt)
        - Abhol- und Lieferdatum
        - Besondere Anforderungen
        - Priorität
        
        Antworte im JSON-Format:
        {{
            "pickup_address": "...",
            "delivery_address": "...",
            "cargo_type": "...",
            "weight": null,
            "volume": null,
            "pickup_date": "YYYY-MM-DD",
            "delivery_date": "YYYY-MM-DD", 
            "special_requirements": ["..."],
            "priority": "normal|express|urgent",
            "customer_id": "{request.customer_id}"
        }}
        """
        
        try:
            response = self.llm(prompt)
            order_data = json.loads(response)
            return TransportOrder(**order_data)
        except Exception as e:
            logging.error(f"Fehler bei Auftragsverarbeitung: {e}")
            raise HTTPException(status_code=500, detail="Auftragsverarbeitung fehlgeschlagen")

# Service-Instanz
order_service = OrderProcessingService()

@app.post("/process-order", response_model=TransportOrder)
async def process_order(request: CustomerRequest):
    """API-Endpoint für Auftragsverarbeitung"""
    return order_service.process_customer_request(request)

@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "order-processing"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)

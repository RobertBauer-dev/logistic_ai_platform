"""
Use Case 6: Driver & Partner Experience
Modellansatz: Speech-to-Text + RAG + Text-to-Speech
"""

from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel
from typing import List, Dict, Optional, Any
import openai
import speech_recognition as sr
import pyttsx3
import io
import wave
import pyaudio
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain.llms import OpenAI
import json
import logging
from datetime import datetime
from enum import Enum

app = FastAPI(title="Logistik KI - Driver & Partner Experience")

class QueryType(str, Enum):
    NEXT_ORDER = "next_order"
    DELIVERY_ADDRESS = "delivery_address"
    ROUTE_INFO = "route_info"
    VEHICLE_STATUS = "vehicle_status"
    WORK_SCHEDULE = "work_schedule"
    EMERGENCY = "emergency"
    GENERAL_QUESTION = "general_question"

class VoiceResponse(BaseModel):
    query_id: str
    query_type: QueryType
    transcribed_text: str
    response_text: str
    response_audio_url: Optional[str] = None
    confidence_score: float
    processing_time: float
    timestamp: str

class DriverContext(BaseModel):
    driver_id: str
    current_location: tuple[float, float]
    current_order_id: Optional[str] = None
    vehicle_id: str
    working_hours: float
    next_break_time: Optional[str] = None
    vehicle_status: str
    route_progress: float

class DriverExperienceService:
    def __init__(self):
        self.openai_client = openai.OpenAI(api_key="your-openai-api-key")
        self.embeddings = OpenAIEmbeddings(openai_api_key="your-openai-api-key")
        self.llm = OpenAI(temperature=0.3, openai_api_key="your-openai-api-key")
        self.vectorstore = None
        self.qa_chain = None
        self.tts_engine = pyttsx3.init()
        self.recognizer = sr.Recognizer()
        self._setup_rag_system()
        self._setup_tts()
    
    def _setup_rag_system(self):
        """RAG-System mit Fahrer-relevanten Informationen aufbauen"""
        driver_documents = [
            "Fahrer Max Mustermann: ID D001, Fahrzeug V001, Route Berlin-Hamburg",
            "Nächster Auftrag: O001, Abholung: Berlin Mitte 09:00, Lieferung: Hamburg Hafen 14:00",
            "Fahrzeug V001: Status OK, Kraftstoff 75%, nächste Wartung in 2000km",
            "Arbeitszeitregelung: Max 10h/Tag, Pause nach 4.5h, Ruhezeit 11h",
            "Notfallkontakte: Dispatcher +49-30-123456, Technik +49-30-789012",
            "Sicherheitsregeln: Anschnallen, Handy nur mit Freisprecheinrichtung, Geschwindigkeitsbegrenzungen beachten",
            "Kundenkommunikation: Freundlich, professionell, Lieferbestätigung einholen",
            "Dokumentation: Lieferschein unterschreiben lassen, Fotos bei Schäden, GPS-Tracking aktiv",
            "Route-Optimierung: Stau umgehen, Mautstraßen vermeiden, Kraftstoff sparen",
            "Wetter: Aktuell sonnig, 15°C, keine Warnungen, Sicht gut"
        ]
        
        # Dokumente in Chunks aufteilen
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=100
        )
        texts = text_splitter.create_documents(driver_documents)
        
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
    
    def _setup_tts(self):
        """Text-to-Speech Engine konfigurieren"""
        voices = self.tts_engine.getProperty('voices')
        # Deutsche Stimme auswählen falls verfügbar
        for voice in voices:
            if 'german' in voice.name.lower() or 'deutsch' in voice.name.lower():
                self.tts_engine.setProperty('voice', voice.id)
                break
        
        self.tts_engine.setProperty('rate', 150)  # Sprechgeschwindigkeit
        self.tts_engine.setProperty('volume', 0.8)  # Lautstärke
    
    def transcribe_audio(self, audio_file: bytes) -> str:
        """Konvertiert Audio zu Text"""
        try:
            # Audio-Datei in temporäres WAV-Format konvertieren
            with io.BytesIO(audio_file) as audio_buffer:
                # Hier würde normalerweise eine Audio-Konvertierung stattfinden
                # Für Demo-Zwecke simulieren wir eine Transkription
                
                # Echte Implementierung mit speech_recognition:
                # audio_data = sr.AudioData(audio_file, sample_rate=44100, sample_width=2)
                # text = self.recognizer.recognize_google(audio_data, language='de-DE')
                
                # Demo-Transkription
                demo_transcriptions = [
                    "Was ist mein nächster Auftrag?",
                    "Wo ist die Lieferadresse?",
                    "Wie ist die Route?",
                    "Wie ist der Status meines Fahrzeugs?",
                    "Wann ist meine nächste Pause?",
                    "Ich habe ein Problem mit dem Fahrzeug"
                ]
                
                # Simuliere zufällige Auswahl für Demo
                import random
                return random.choice(demo_transcriptions)
                
        except Exception as e:
            logging.error(f"Transkriptionsfehler: {e}")
            raise HTTPException(status_code=500, detail="Spracherkennung fehlgeschlagen")
    
    def classify_query_type(self, text: str) -> QueryType:
        """Klassifiziert den Typ der Fahreranfrage"""
        text_lower = text.lower()
        
        if any(keyword in text_lower for keyword in ["nächster", "nächste", "auftrag", "order", "next"]):
            return QueryType.NEXT_ORDER
        elif any(keyword in text_lower for keyword in ["adresse", "wo", "lieferung", "delivery", "address"]):
            return QueryType.DELIVERY_ADDRESS
        elif any(keyword in text_lower for keyword in ["route", "weg", "navigation", "fahrt"]):
            return QueryType.ROUTE_INFO
        elif any(keyword in text_lower for keyword in ["fahrzeug", "auto", "truck", "status", "kraftstoff"]):
            return QueryType.VEHICLE_STATUS
        elif any(keyword in text_lower for keyword in ["pause", "arbeit", "zeit", "schluss", "ende"]):
            return QueryType.WORK_SCHEDULE
        elif any(keyword in text_lower for keyword in ["problem", "notfall", "hilfe", "emergency", "panne"]):
            return QueryType.EMERGENCY
        else:
            return QueryType.GENERAL_QUESTION
    
    def generate_voice_response(self, query: str, query_type: QueryType, driver_context: DriverContext) -> str:
        """Generiert sprachbasierte Antwort mit RAG"""
        
        # RAG: Relevante Informationen abrufen
        context_query = f"Fahrer {driver_context.driver_id}: {query}"
        context = self.qa_chain.run(context_query)
        
        # Spezifische Prompts für verschiedene Query-Typen
        if query_type == QueryType.NEXT_ORDER:
            prompt = f"""
            Als Logistik-Assistent, beantworte die Fahreranfrage über den nächsten Auftrag.
            
            Fahreranfrage: {query}
            Fahrer-Kontext: {driver_context.dict()}
            Relevante Informationen: {context}
            
            Gib eine kurze, präzise Antwort (max. 2 Sätze) auf Deutsch:
            - Nächster Auftrag
            - Abholzeit und -ort
            - Lieferzeit und -ort
            - Besondere Hinweise
            
            Verwende eine freundliche, professionelle Sprache.
            """
        
        elif query_type == QueryType.DELIVERY_ADDRESS:
            prompt = f"""
            Als Logistik-Assistent, beantworte die Fahreranfrage über Lieferadressen.
            
            Fahreranfrage: {query}
            Fahrer-Kontext: {driver_context.dict()}
            Relevante Informationen: {context}
            
            Gib eine klare Antwort mit:
            - Vollständige Adresse
            - Anfahrtshinweise
            - Kontaktperson falls bekannt
            - Besondere Anweisungen
            
            Maximal 3 Sätze, auf Deutsch.
            """
        
        elif query_type == QueryType.ROUTE_INFO:
            prompt = f"""
            Als Logistik-Assistent, beantworte die Fahreranfrage über Routeninformationen.
            
            Fahreranfrage: {query}
            Fahrer-Kontext: {driver_context.dict()}
            Relevante Informationen: {context}
            
            Gib Routeninformationen:
            - Geschätzte Fahrzeit
            - Entfernung
            - Verkehrshinweise
            - Alternative Routen falls nötig
            
            Kurz und präzise, auf Deutsch.
            """
        
        elif query_type == QueryType.VEHICLE_STATUS:
            prompt = f"""
            Als Logistik-Assistent, beantworte die Fahreranfrage über den Fahrzeugstatus.
            
            Fahreranfrage: {query}
            Fahrer-Kontext: {driver_context.dict()}
            Relevante Informationen: {context}
            
            Gib Fahrzeuginformationen:
            - Aktueller Status
            - Kraftstoffstand
            - Wartungsstatus
            - Warnungen oder Probleme
            
            Maximal 2-3 Sätze, auf Deutsch.
            """
        
        elif query_type == QueryType.WORK_SCHEDULE:
            prompt = f"""
            Als Logistik-Assistent, beantworte die Fahreranfrage über Arbeitszeiten und Pausen.
            
            Fahreranfrage: {query}
            Fahrer-Kontext: {driver_context.dict()}
            Relevante Informationen: {context}
            
            Gib Arbeitszeitinformationen:
            - Aktuelle Arbeitszeit
            - Nächste Pause
            - Arbeitsende
            - Ruhezeiten
            
            Kurz und verständlich, auf Deutsch.
            """
        
        elif query_type == QueryType.EMERGENCY:
            prompt = f"""
            Als Logistik-Assistent, beantworte die Fahreranfrage über Notfälle oder Probleme.
            
            Fahreranfrage: {query}
            Fahrer-Kontext: {driver_context.dict()}
            Relevante Informationen: {context}
            
            Gib sofortige Hilfe:
            - Erste Schritte
            - Notfallkontakte
            - Sofortige Maßnahmen
            - Unterstützung verfügbar
            
            Kurz, klar und beruhigend, auf Deutsch.
            """
        
        else:  # GENERAL_QUESTION
            prompt = f"""
            Als Logistik-Assistent, beantworte die allgemeine Fahreranfrage.
            
            Fahreranfrage: {query}
            Fahrer-Kontext: {driver_context.dict()}
            Relevante Informationen: {context}
            
            Gib eine hilfreiche Antwort basierend auf den verfügbaren Informationen.
            Maximal 2-3 Sätze, auf Deutsch.
            """
        
        try:
            response = self.openai_client.chat.completions.create(
                model="gpt-4",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            logging.error(f"Fehler bei Antwortgenerierung: {e}")
            return "Entschuldigung, ich konnte Ihre Anfrage nicht verarbeiten. Bitte versuchen Sie es erneut."
    
    def text_to_speech(self, text: str) -> bytes:
        """Konvertiert Text zu Audio"""
        try:
            # Audio in Datei speichern
            audio_file = "temp_response.wav"
            self.tts_engine.save_to_file(text, audio_file)
            self.tts_engine.runAndWait()
            
            # Audio-Datei lesen und zurückgeben
            with open(audio_file, "rb") as f:
                audio_data = f.read()
            
            # Temporäre Datei löschen
            import os
            os.remove(audio_file)
            
            return audio_data
            
        except Exception as e:
            logging.error(f"TTS-Fehler: {e}")
            raise HTTPException(status_code=500, detail="Text-to-Speech fehlgeschlagen")
    
    def process_voice_query(self, audio_file: bytes, driver_context: DriverContext) -> VoiceResponse:
        """Hauptmethode für Sprachverarbeitung"""
        start_time = datetime.now()
        
        # Audio zu Text transkribieren
        transcribed_text = self.transcribe_audio(audio_file)
        
        # Query-Typ klassifizieren
        query_type = self.classify_query_type(transcribed_text)
        
        # Antwort generieren
        response_text = self.generate_voice_response(transcribed_text, query_type, driver_context)
        
        # Text zu Audio konvertieren
        response_audio = self.text_to_speech(response_text)
        
        # Audio-URL generieren (in echter Implementierung würde hier ein File-Service verwendet)
        response_audio_url = f"/audio/response_{datetime.now().strftime('%Y%m%d_%H%M%S')}.wav"
        
        processing_time = (datetime.now() - start_time).total_seconds()
        
        return VoiceResponse(
            query_id=f"voice_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            query_type=query_type,
            transcribed_text=transcribed_text,
            response_text=response_text,
            response_audio_url=response_audio_url,
            confidence_score=0.85,  # Simuliert
            processing_time=processing_time,
            timestamp=datetime.now().isoformat()
        )

# Service-Instanz
driver_service = DriverExperienceService()

@app.post("/voice-query", response_model=VoiceResponse)
async def process_voice_query(
    audio_file: UploadFile = File(...),
    driver_id: str = "D001"
):
    """API-Endpoint für Sprachverarbeitung"""
    
    if not audio_file.content_type.startswith('audio/'):
        raise HTTPException(status_code=400, detail="Nur Audiodateien werden unterstützt")
    
    # Audio-Datei lesen
    audio_data = await audio_file.read()
    
    # Fahrer-Kontext (in echter Implementierung aus Datenbank)
    driver_context = DriverContext(
        driver_id=driver_id,
        current_location=(52.5200, 13.4050),  # Berlin
        current_order_id="O001",
        vehicle_id="V001",
        working_hours=6.5,
        next_break_time="12:00",
        vehicle_status="OK",
        route_progress=0.3
    )
    
    # Sprachverarbeitung
    result = driver_service.process_voice_query(audio_data, driver_context)
    
    return result

@app.post("/text-query", response_model=VoiceResponse)
async def process_text_query(
    query: str,
    driver_id: str = "D001"
):
    """API-Endpoint für Text-basierte Anfragen (für Testing)"""
    
    # Fahrer-Kontext
    driver_context = DriverContext(
        driver_id=driver_id,
        current_location=(52.5200, 13.4050),
        current_order_id="O001",
        vehicle_id="V001",
        working_hours=6.5,
        next_break_time="12:00",
        vehicle_status="OK",
        route_progress=0.3
    )
    
    # Query-Typ klassifizieren
    query_type = driver_service.classify_query_type(query)
    
    # Antwort generieren
    response_text = driver_service.generate_voice_response(query, query_type, driver_context)
    
    return VoiceResponse(
        query_id=f"text_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        query_type=query_type,
        transcribed_text=query,
        response_text=response_text,
        response_audio_url=None,
        confidence_score=0.9,
        processing_time=0.5,
        timestamp=datetime.now().isoformat()
    )

@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "driver-experience"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8006)

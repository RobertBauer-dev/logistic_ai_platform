# Logistik KI Platform

Eine umfassende KI-gestützte Logistikplattform mit 6 Haupt-Use Cases, die moderne Machine Learning und Generative AI Technologien nutzt.

## 🚀 Use Cases & Modellansätze

### 1. Auftragsannahme & Kundenkommunikation
- **Modellansatz**: LLM + RAG (Retrieval Augmented Generation)
- **Workflow**: Kundenanfragen → RAG-Kontext → LLM-Strukturierung → Transportauftrag
- **Technologie**: GPT-4, LangChain, ChromaDB
- **Port**: 8001

### 2. Dispo & Routing
- **Modellansatz**: Optimierungsalgorithmus (OR-Tools) + LLM für Vorschläge
- **Workflow**: Aufträge + Fahrer → VRP-Optimierung → Route-Zuordnung → LLM-Empfehlungen
- **Technologie**: OR-Tools, Scikit-learn, GPT-4
- **Port**: 8002

### 3. Dokumente & Compliance
- **Modellansatz**: OCR + LLM Parsing
- **Workflow**: Dokument-Upload → OCR → LLM-Parsing → Compliance-Prüfung
- **Technologie**: Tesseract, OpenCV, GPT-4
- **Port**: 8003

### 4. Monitoring & Exception Handling
- **Modellansatz**: Anomaly Detection (ML) + LLM für Handlungsvorschläge
- **Workflow**: Monitoring-Daten → Anomalie-Erkennung → Alert-Generierung → LLM-Empfehlungen
- **Technologie**: Isolation Forest, DBSCAN, GPT-4
- **Port**: 8004

### 5. Business Intelligence & Analytics
- **Modellansatz**: RAG + LLM für automatische Reports
- **Workflow**: KPI-Daten → RAG-Kontext → LLM-Analyse → Automatische Berichte
- **Technologie**: LangChain, ChromaDB, GPT-4
- **Port**: 8005

### 6. Driver & Partner Experience
- **Modellansatz**: Speech-to-Text + RAG + Text-to-Speech
- **Workflow**: Sprachinput → STT → RAG-Query → LLM-Antwort → TTS
- **Technologie**: SpeechRecognition, pyttsx3, LangChain, GPT-4
- **Port**: 8006

## 🛠️ Installation

```bash
# Repository klonen
git clone <repository-url>
cd logistic_ai_platform

# Virtual Environment erstellen
python -m venv venv
source venv/bin/activate  # Linux/Mac
# oder
venv\Scripts\activate  # Windows

# Dependencies installieren
pip install -r requirements.txt

# OpenAI API Key setzen
export OPENAI_API_KEY="your-openai-api-key"
```

## 🚀 Starten der Services

### Alle Services gleichzeitig starten:
```bash
# Terminal 1 - Auftragsannahme
python use_case_1_order_processing.py

# Terminal 2 - Dispo & Routing
python use_case_2_dispatch_routing.py

# Terminal 3 - Dokumentenverarbeitung
python use_case_3_document_processing.py

# Terminal 4 - Monitoring
python use_case_4_monitoring_exception.py

# Terminal 5 - Business Intelligence
python use_case_5_business_intelligence.py

# Terminal 6 - Driver Experience
python use_case_6_driver_experience.py
```

## 📡 API Endpoints

### Use Case 1: Auftragsannahme
- `POST /process-order` - Kundenanfrage verarbeiten
- `GET /health` - Service-Status

### Use Case 2: Dispo & Routing
- `POST /assign-orders` - Aufträge zuordnen
- `GET /health` - Service-Status

### Use Case 3: Dokumentenverarbeitung
- `POST /process-document` - Dokument verarbeiten
- `GET /health` - Service-Status

### Use Case 4: Monitoring
- `POST /monitor` - System überwachen
- `GET /alerts/history` - Alert-Historie
- `GET /health` - Service-Status

### Use Case 5: Business Intelligence
- `POST /generate-report` - Bericht generieren
- `GET /kpis` - KPI-Daten abrufen
- `GET /health` - Service-Status

### Use Case 6: Driver Experience
- `POST /voice-query` - Sprachanfrage verarbeiten
- `POST /text-query` - Textanfrage verarbeiten
- `GET /health` - Service-Status

## 🔧 Konfiguration

### Umgebungsvariablen
```bash
OPENAI_API_KEY=your-openai-api-key
EMBEDDING_MODEL=text-embedding-ada-002
LLM_MODEL=gpt-4
```

### Service-Konfiguration
Jeder Service läuft auf einem eigenen Port (8001-8006) und kann unabhängig konfiguriert werden.

## 📊 Beispiel-Requests

### Auftragsannahme
```bash
curl -X POST "http://localhost:8001/process-order" \
  -H "Content-Type: application/json" \
  -d '{
    "message": "Ich brauche eine Lieferung von Berlin nach Hamburg morgen um 14 Uhr",
    "customer_id": "C001"
  }'
```

### Dokumentenverarbeitung
```bash
curl -X POST "http://localhost:8003/process-document" \
  -F "file=@lieferschein.jpg" \
  -F "document_id=DOC001"
```

### Business Intelligence
```bash
curl -X POST "http://localhost:8005/generate-report" \
  -H "Content-Type: application/json" \
  -d '{
    "report_type": "daily_summary",
    "data_period": {
      "start_date": "2024-01-01",
      "end_date": "2024-01-01"
    }
  }'
```

## 🏗️ Architektur

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Use Case 1    │    │   Use Case 2    │    │   Use Case 3    │
│ Auftragsannahme │    │ Dispo & Routing │    │   Dokumente     │
│   LLM + RAG     │    │ OR-Tools + LLM  │    │  OCR + LLM      │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         └───────────────────────┼───────────────────────┘
                                 │
         ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
         │   Use Case 4    │    │   Use Case 5    │    │   Use Case 6    │
         │   Monitoring    │    │ Business Intel  │    │ Driver Experience│
         │ Anomaly + LLM   │    │   RAG + LLM     │    │ STT + RAG + TTS │
         └─────────────────┘    └─────────────────┘    └─────────────────┘
```

## 🔍 Monitoring & Logging

Jeder Service bietet:
- Health Check Endpoints
- Strukturiertes Logging
- Error Handling
- Performance Metriken

## 🚀 Deployment

### Docker (empfohlen)
```bash
# Dockerfile für jeden Service erstellen
docker build -t logistic-ai-platform .
docker run -p 8001-8006:8001-8006 logistic-ai-platform
```

### Kubernetes
```yaml
# Kubernetes Manifests für jeden Service
apiVersion: apps/v1
kind: Deployment
metadata:
  name: logistic-ai-platform
spec:
  replicas: 3
  selector:
    matchLabels:
      app: logistic-ai-platform
  template:
    metadata:
      labels:
        app: logistic-ai-platform
    spec:
      containers:
      - name: logistic-ai-platform
        image: logistic-ai-platform:latest
        ports:
        - containerPort: 8001-8006
```

## 📈 Skalierung

- **Horizontal**: Jeder Service kann unabhängig skaliert werden
- **Vertical**: GPU-Unterstützung für LLM-Inferenz
- **Caching**: Redis für RAG-Vector Stores
- **Load Balancing**: Nginx oder HAProxy

## 🔒 Sicherheit

- API-Key Management
- Input Validation
- Rate Limiting
- CORS-Konfiguration
- Audit Logging

## 📝 Entwicklung

### Code-Struktur
```
logistic_ai_platform/
├── use_case_1_order_processing.py
├── use_case_2_dispatch_routing.py
├── use_case_3_document_processing.py
├── use_case_4_monitoring_exception.py
├── use_case_5_business_intelligence.py
├── use_case_6_driver_experience.py
├── requirements.txt
└── README.md
```

### Testing
```bash
# Unit Tests
pytest tests/

# Integration Tests
pytest tests/integration/

# Load Tests
pytest tests/load/
```

## 🤝 Contributing

1. Fork das Repository
2. Feature Branch erstellen (`git checkout -b feature/AmazingFeature`)
3. Commits (`git commit -m 'Add some AmazingFeature'`)
4. Push (`git push origin feature/AmazingFeature`)
5. Pull Request öffnen

## 📄 Lizenz

Dieses Projekt ist unter der MIT-Lizenz lizenziert - siehe [LICENSE](LICENSE) Datei für Details.

## 🆘 Support

Bei Fragen oder Problemen:
- Issues auf GitHub erstellen
- Dokumentation konsultieren
- Community Forum nutzen

---

**Entwickelt mit ❤️ für die moderne Logistik**

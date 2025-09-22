"""
Use Case 4: Monitoring & Exception Handling
Modellansatz: Anomaly Detection (ML) + LLM für Handlungsvorschläge
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Optional, Any
import openai
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
import joblib
from datetime import datetime, timedelta
import json
import logging
import asyncio
from enum import Enum

app = FastAPI(title="Logistik KI - Monitoring & Exception Handling")

class AlertSeverity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

class AlertType(str, Enum):
    DELAY = "delay"
    SLA_BREACH = "sla_breach"
    ROUTE_DEVIATION = "route_deviation"
    CAPACITY_OVERLOAD = "capacity_overload"
    DRIVER_FATIGUE = "driver_fatigue"
    VEHICLE_MAINTENANCE = "vehicle_maintenance"

class Alert(BaseModel):
    alert_id: str
    alert_type: AlertType
    severity: AlertSeverity
    timestamp: str
    description: str
    affected_entities: List[str]  # order_ids, driver_ids, vehicle_ids
    metrics: Dict[str, Any]
    suggested_actions: List[str]
    confidence_score: float

class MonitoringData(BaseModel):
    timestamp: str
    order_id: str
    driver_id: str
    vehicle_id: str
    current_location: tuple[float, float]
    planned_location: tuple[float, float]
    delivery_time_planned: str
    delivery_time_actual: Optional[str] = None
    distance_remaining: float
    fuel_level: float
    driver_working_hours: float
    vehicle_speed: float
    weather_conditions: str
    traffic_density: float

class ExceptionHandlingService:
    def __init__(self):
        self.openai_client = openai.OpenAI(api_key="your-openai-api-key")
        self.anomaly_models = {}
        self.scalers = {}
        self.alert_history = []
        self._initialize_models()
    
    def _initialize_models(self):
        """Initialisiert ML-Modelle für verschiedene Anomalie-Typen"""
        # Isolation Forest für allgemeine Anomalien
        self.anomaly_models['general'] = IsolationForest(
            contamination=0.1,
            random_state=42
        )
        
        # DBSCAN für Cluster-basierte Anomalie-Erkennung
        self.anomaly_models['clustering'] = DBSCAN(
            eps=0.5,
            min_samples=5
        )
        
        # Scaler für Feature-Normalisierung
        self.scalers['general'] = StandardScaler()
    
    def extract_features(self, data: MonitoringData) -> np.ndarray:
        """Extrahiert Features für ML-Modelle"""
        features = [
            data.distance_remaining,
            data.fuel_level,
            data.driver_working_hours,
            data.vehicle_speed,
            data.traffic_density,
            # Zeit-basierte Features
            self._calculate_time_delay(data),
            self._calculate_location_deviation(data),
            self._calculate_route_efficiency(data)
        ]
        return np.array(features).reshape(1, -1)
    
    def _calculate_time_delay(self, data: MonitoringData) -> float:
        """Berechnet Zeitverzögerung in Minuten"""
        if not data.delivery_time_actual:
            return 0.0
        
        try:
            planned = datetime.fromisoformat(data.delivery_time_planned)
            actual = datetime.fromisoformat(data.delivery_time_actual)
            delay = (actual - planned).total_seconds() / 60
            return max(0, delay)  # Nur positive Verzögerungen
        except:
            return 0.0
    
    def _calculate_location_deviation(self, data: MonitoringData) -> float:
        """Berechnet Abweichung von geplanter Route in km"""
        try:
            current_lat, current_lon = data.current_location
            planned_lat, planned_lon = data.planned_location
            
            # Haversine-Distanz
            R = 6371  # Erdradius in km
            dlat = np.radians(planned_lat - current_lat)
            dlon = np.radians(planned_lon - current_lon)
            a = (np.sin(dlat/2) * np.sin(dlat/2) + 
                 np.cos(np.radians(current_lat)) * np.cos(np.radians(planned_lat)) * 
                 np.sin(dlon/2) * np.sin(dlon/2))
            c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
            distance = R * c
            
            return distance
        except:
            return 0.0
    
    def _calculate_route_efficiency(self, data: MonitoringData) -> float:
        """Berechnet Routeneffizienz (0-1, höher = besser)"""
        # Kombiniert Geschwindigkeit, Kraftstoffverbrauch, Verkehr
        speed_score = min(1.0, data.vehicle_speed / 80)  # 80 km/h = optimal
        fuel_score = data.fuel_level / 100
        traffic_score = 1.0 - (data.traffic_density / 100)
        
        return (speed_score * 0.4 + fuel_score * 0.3 + traffic_score * 0.3)
    
    def detect_anomalies(self, monitoring_data: List[MonitoringData]) -> List[Alert]:
        """Erkennt Anomalien in Monitoring-Daten"""
        alerts = []
        
        for data in monitoring_data:
            # Features extrahieren
            features = self.extract_features(data)
            
            # Verschiedene Anomalie-Typen prüfen
            alerts.extend(self._check_delivery_delays(data))
            alerts.extend(self._check_sla_breaches(data))
            alerts.extend(self._check_route_deviations(data))
            alerts.extend(self._check_capacity_issues(data))
            alerts.extend(self._check_driver_fatigue(data))
            alerts.extend(self._check_vehicle_issues(data))
        
        return alerts
    
    def _check_delivery_delays(self, data: MonitoringData) -> List[Alert]:
        """Prüft auf Lieferverzögerungen"""
        alerts = []
        
        if data.delivery_time_actual:
            delay_minutes = self._calculate_time_delay(data)
            
            if delay_minutes > 30:  # 30 Minuten Verzögerung
                severity = AlertSeverity.CRITICAL if delay_minutes > 120 else AlertSeverity.HIGH
                
                alert = Alert(
                    alert_id=f"delay_{data.order_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                    alert_type=AlertType.DELAY,
                    severity=severity,
                    timestamp=datetime.now().isoformat(),
                    description=f"Lieferverzögerung von {delay_minutes:.0f} Minuten für Auftrag {data.order_id}",
                    affected_entities=[data.order_id, data.driver_id],
                    metrics={"delay_minutes": delay_minutes},
                    suggested_actions=[],
                    confidence_score=0.9
                )
                alerts.append(alert)
        
        return alerts
    
    def _check_sla_breaches(self, data: MonitoringData) -> List[Alert]:
        """Prüft auf SLA-Verletzungen"""
        alerts = []
        
        # Beispiel: 24h SLA für Express-Lieferungen
        planned_delivery = datetime.fromisoformat(data.delivery_time_planned)
        sla_deadline = planned_delivery + timedelta(hours=24)
        
        if datetime.now() > sla_deadline and not data.delivery_time_actual:
            alert = Alert(
                alert_id=f"sla_{data.order_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                alert_type=AlertType.SLA_BREACH,
                severity=AlertSeverity.CRITICAL,
                timestamp=datetime.now().isoformat(),
                description=f"SLA-Verletzung: Auftrag {data.order_id} nicht innerhalb 24h geliefert",
                affected_entities=[data.order_id, data.driver_id],
                metrics={"sla_deadline": sla_deadline.isoformat()},
                suggested_actions=[],
                confidence_score=1.0
            )
            alerts.append(alert)
        
        return alerts
    
    def _check_route_deviations(self, data: MonitoringData) -> List[Alert]:
        """Prüft auf Routenabweichungen"""
        alerts = []
        
        deviation_km = self._calculate_location_deviation(data)
        
        if deviation_km > 5:  # 5km Abweichung
            severity = AlertSeverity.HIGH if deviation_km > 20 else AlertSeverity.MEDIUM
            
            alert = Alert(
                alert_id=f"route_{data.order_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                alert_type=AlertType.ROUTE_DEVIATION,
                severity=severity,
                timestamp=datetime.now().isoformat(),
                description=f"Routenabweichung von {deviation_km:.1f}km für Auftrag {data.order_id}",
                affected_entities=[data.order_id, data.driver_id],
                metrics={"deviation_km": deviation_km},
                suggested_actions=[],
                confidence_score=0.8
            )
            alerts.append(alert)
        
        return alerts
    
    def _check_capacity_issues(self, data: MonitoringData) -> List[Alert]:
        """Prüft auf Kapazitätsprobleme"""
        alerts = []
        
        # Beispiel: Kraftstoff unter 20%
        if data.fuel_level < 20:
            alert = Alert(
                alert_id=f"fuel_{data.vehicle_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                alert_type=AlertType.CAPACITY_OVERLOAD,
                severity=AlertSeverity.MEDIUM,
                timestamp=datetime.now().isoformat(),
                description=f"Kraftstoff niedrig: {data.fuel_level}% für Fahrzeug {data.vehicle_id}",
                affected_entities=[data.vehicle_id, data.driver_id],
                metrics={"fuel_level": data.fuel_level},
                suggested_actions=[],
                confidence_score=0.9
            )
            alerts.append(alert)
        
        return alerts
    
    def _check_driver_fatigue(self, data: MonitoringData) -> List[Alert]:
        """Prüft auf Fahrermüdigkeit"""
        alerts = []
        
        # Beispiel: Über 10 Arbeitsstunden
        if data.driver_working_hours > 10:
            alert = Alert(
                alert_id=f"fatigue_{data.driver_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                alert_type=AlertType.DRIVER_FATIGUE,
                severity=AlertSeverity.HIGH,
                timestamp=datetime.now().isoformat(),
                description=f"Fahrermüdigkeit: {data.driver_working_hours:.1f}h Arbeitszeit für Fahrer {data.driver_id}",
                affected_entities=[data.driver_id],
                metrics={"working_hours": data.driver_working_hours},
                suggested_actions=[],
                confidence_score=0.8
            )
            alerts.append(alert)
        
        return alerts
    
    def _check_vehicle_issues(self, data: MonitoringData) -> List[Alert]:
        """Prüft auf Fahrzeugprobleme"""
        alerts = []
        
        # Beispiel: Sehr niedrige Geschwindigkeit bei normalem Verkehr
        if data.vehicle_speed < 20 and data.traffic_density < 50:
            alert = Alert(
                alert_id=f"vehicle_{data.vehicle_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                alert_type=AlertType.VEHICLE_MAINTENANCE,
                severity=AlertSeverity.MEDIUM,
                timestamp=datetime.now().isoformat(),
                description=f"Fahrzeugproblem: Niedrige Geschwindigkeit ({data.vehicle_speed} km/h) bei normalem Verkehr",
                affected_entities=[data.vehicle_id, data.driver_id],
                metrics={"speed": data.vehicle_speed, "traffic_density": data.traffic_density},
                suggested_actions=[],
                confidence_score=0.6
            )
            alerts.append(alert)
        
        return alerts
    
    def generate_action_recommendations(self, alert: Alert) -> List[str]:
        """LLM generiert Handlungsempfehlungen für Alerts"""
        
        prompt = f"""
        Als erfahrener Logistik-Manager, analysiere folgenden Alert und gib konkrete Handlungsempfehlungen:
        
        Alert-Typ: {alert.alert_type}
        Schweregrad: {alert.severity}
        Beschreibung: {alert.description}
        Betroffene Entitäten: {', '.join(alert.affected_entities)}
        Metriken: {json.dumps(alert.metrics, indent=2)}
        
        Gib 3-5 konkrete, umsetzbare Handlungsempfehlungen:
        1. Sofortmaßnahmen (innerhalb 15 Minuten)
        2. Kurzfristige Maßnahmen (innerhalb 1 Stunde)
        3. Mittelfristige Maßnahmen (innerhalb 4 Stunden)
        4. Präventive Maßnahmen (für die Zukunft)
        5. Kommunikationsmaßnahmen (Kunden, Partner)
        
        Antworte strukturiert und praxisorientiert.
        """
        
        try:
            response = self.openai_client.chat.completions.create(
                model="gpt-4",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3
            )
            
            recommendations = response.choices[0].message.content
            # Empfehlungen in Liste aufteilen
            action_list = [line.strip() for line in recommendations.split('\n') if line.strip() and not line.strip().startswith(('Alert-Typ', 'Schweregrad', 'Beschreibung', 'Betroffene', 'Metriken', 'Gib', 'Antworte'))]
            
            return action_list[:5]  # Maximal 5 Empfehlungen
            
        except Exception as e:
            logging.error(f"Fehler bei LLM-Empfehlung: {e}")
            return ["Fehler bei der Generierung von Empfehlungen"]
    
    async def process_alerts(self, alerts: List[Alert]) -> List[Alert]:
        """Verarbeitet Alerts und fügt Handlungsempfehlungen hinzu"""
        processed_alerts = []
        
        for alert in alerts:
            # Handlungsempfehlungen generieren
            recommendations = self.generate_action_recommendations(alert)
            alert.suggested_actions = recommendations
            
            # Alert zur Historie hinzufügen
            self.alert_history.append(alert)
            processed_alerts.append(alert)
        
        return processed_alerts

# Service-Instanz
monitoring_service = ExceptionHandlingService()

@app.post("/monitor", response_model=List[Alert])
async def monitor_system(monitoring_data: List[MonitoringData]):
    """API-Endpoint für System-Monitoring"""
    
    # Anomalien erkennen
    alerts = monitoring_service.detect_anomalies(monitoring_data)
    
    # Alerts verarbeiten und Empfehlungen hinzufügen
    processed_alerts = await monitoring_service.process_alerts(alerts)
    
    return processed_alerts

@app.get("/alerts/history")
async def get_alert_history(limit: int = 100):
    """Gibt Alert-Historie zurück"""
    return monitoring_service.alert_history[-limit:]

@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "monitoring-exception"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8004)

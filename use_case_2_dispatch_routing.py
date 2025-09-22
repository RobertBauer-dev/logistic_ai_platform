"""
Use Case 2: Dispo & Routing
Modellansatz: Optimierungsalgorithmus (OR-Tools) + LLM für Vorschläge
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Optional, Tuple
import openai
from ortools.constraint_solver import routing_enums_pb2
from ortools.constraint_solver import pywrapcp
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import json
import logging

app = FastAPI(title="Logistik KI - Dispo & Routing")

class Driver(BaseModel):
    driver_id: str
    name: str
    current_location: Tuple[float, float]  # (lat, lon)
    vehicle_type: str
    capacity_weight: float
    capacity_volume: float
    working_hours_start: str
    working_hours_end: str
    skills: List[str] = []
    current_load_weight: float = 0.0
    current_load_volume: float = 0.0

class TransportOrder(BaseModel):
    order_id: str
    pickup_address: str
    delivery_address: str
    pickup_coords: Tuple[float, float]
    delivery_coords: Tuple[float, float]
    cargo_type: str
    weight: float
    volume: float
    pickup_time_window: Tuple[str, str]  # (start, end)
    delivery_time_window: Tuple[str, str]
    priority: str
    special_requirements: List[str] = []

class RouteAssignment(BaseModel):
    driver_id: str
    assigned_orders: List[str]
    route_coordinates: List[Tuple[float, float]]
    estimated_duration: float
    total_distance: float
    efficiency_score: float

class DispatchService:
    def __init__(self):
        self.openai_client = openai.OpenAI(api_key="your-openai-api-key")
        self.drivers: Dict[str, Driver] = {}
        self.orders: Dict[str, TransportOrder] = {}
    
    def add_driver(self, driver: Driver):
        """Fahrer zum System hinzufügen"""
        self.drivers[driver.driver_id] = driver
    
    def add_order(self, order: TransportOrder):
        """Auftrag zum System hinzufügen"""
        self.orders[order.order_id] = order
    
    def calculate_distance_matrix(self, locations: List[Tuple[float, float]]) -> List[List[int]]:
        """Berechnet Distanzmatrix zwischen allen Standorten"""
        def haversine_distance(coord1: Tuple[float, float], coord2: Tuple[float, float]) -> float:
            """Haversine-Formel für Distanzberechnung"""
            lat1, lon1 = coord1
            lat2, lon2 = coord2
            
            R = 6371  # Erdradius in km
            
            dlat = np.radians(lat2 - lat1)
            dlon = np.radians(lon2 - lon1)
            
            a = (np.sin(dlat/2) * np.sin(dlat/2) + 
                 np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * 
                 np.sin(dlon/2) * np.sin(dlon/2))
            
            c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
            distance = R * c
            
            return int(distance * 1000)  # In Metern, als Integer
        
        num_locations = len(locations)
        distance_matrix = [[0] * num_locations for _ in range(num_locations)]
        
        for i in range(num_locations):
            for j in range(num_locations):
                if i != j:
                    distance_matrix[i][j] = haversine_distance(locations[i], locations[j])
        
        return distance_matrix
    
    def solve_vehicle_routing(self, driver: Driver, available_orders: List[TransportOrder]) -> RouteAssignment:
        """Löst VRP für einen Fahrer mit verfügbaren Aufträgen"""
        
        # Alle Standorte sammeln (Fahrer-Position + Pickup/Delivery)
        locations = [driver.current_location]
        order_mapping = {}
        
        for order in available_orders:
            locations.append(order.pickup_coords)
            locations.append(order.delivery_coords)
            order_mapping[len(locations)-2] = (order.order_id, 'pickup')
            order_mapping[len(locations)-1] = (order.order_id, 'delivery')
        
        # Distanzmatrix berechnen
        distance_matrix = self.calculate_distance_matrix(locations)
        
        # OR-Tools VRP Setup
        manager = pywrapcp.RoutingIndexManager(
            len(locations), 1, 0  # locations, vehicles, depot
        )
        routing = pywrapcp.RoutingModel(manager)
        
        def distance_callback(from_index, to_index):
            from_node = manager.IndexToNode(from_index)
            to_node = manager.IndexToNode(to_index)
            return distance_matrix[from_node][to_node]
        
        transit_callback_index = routing.RegisterTransitCallback(distance_callback)
        routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)
        
        # Zeitfenster-Constraints
        time_dimension_name = 'Time'
        routing.AddDimension(
            transit_callback_index,
            30,  # allow waiting time
            1440,  # maximum time per vehicle (24h in minutes)
            False,  # Don't force start cumul to zero
            time_dimension_name
        )
        time_dimension = routing.GetDimensionOrDie(time_dimension_name)
        
        # Solver-Parameter
        search_parameters = pywrapcp.DefaultRoutingSearchParameters()
        search_parameters.first_solution_strategy = (
            routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
        )
        search_parameters.local_search_metaheuristic = (
            routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
        )
        search_parameters.time_limit.seconds = 30
        
        # Problem lösen
        solution = routing.SolveWithParameters(search_parameters)
        
        if solution:
            # Route extrahieren
            assigned_orders = []
            route_coords = [driver.current_location]
            total_distance = 0
            
            index = routing.Start(0)
            while not routing.IsEnd(index):
                node_index = manager.IndexToNode(index)
                if node_index > 0:  # Nicht Depot
                    if node_index in order_mapping:
                        order_id, action = order_mapping[node_index]
                        if order_id not in assigned_orders:
                            assigned_orders.append(order_id)
                
                route_coords.append(locations[node_index])
                previous_index = index
                index = solution.Value(routing.NextVar(index))
                total_distance += routing.GetArcCostForVehicle(
                    previous_index, index, 0
                )
            
            # Effizienz-Score berechnen
            efficiency_score = self._calculate_efficiency_score(
                driver, assigned_orders, total_distance
            )
            
            return RouteAssignment(
                driver_id=driver.driver_id,
                assigned_orders=assigned_orders,
                route_coordinates=route_coords,
                estimated_duration=total_distance / 1000 / 50 * 60,  # Annahme: 50 km/h
                total_distance=total_distance,
                efficiency_score=efficiency_score
            )
        
        return RouteAssignment(
            driver_id=driver.driver_id,
            assigned_orders=[],
            route_coordinates=[driver.current_location],
            estimated_duration=0,
            total_distance=0,
            efficiency_score=0
        )
    
    def _calculate_efficiency_score(self, driver: Driver, orders: List[str], distance: float) -> float:
        """Berechnet Effizienz-Score für Route"""
        if not orders:
            return 0.0
        
        # Gewichtung: Kapazitätsauslastung, Distanz, Anzahl Aufträge
        total_weight = sum(self.orders[order_id].weight for order_id in orders)
        total_volume = sum(self.orders[order_id].volume for order_id in orders)
        
        capacity_utilization = (total_weight / driver.capacity_weight + 
                              total_volume / driver.capacity_volume) / 2
        
        # Normalisierte Distanz (je niedriger, desto besser)
        distance_score = max(0, 1 - (distance / 100000))  # 100km = 0 Score
        
        # Anzahl Aufträge
        order_score = min(1.0, len(orders) / 5)  # Max 5 Aufträge = Score 1
        
        return (capacity_utilization * 0.4 + distance_score * 0.4 + order_score * 0.2)
    
    def generate_dispatch_recommendations(self, assignments: List[RouteAssignment]) -> str:
        """LLM generiert Empfehlungen für Dispatcher"""
        
        assignment_summary = []
        for assignment in assignments:
            if assignment.assigned_orders:
                assignment_summary.append({
                    "driver_id": assignment.driver_id,
                    "orders": assignment.assigned_orders,
                    "efficiency": assignment.efficiency_score,
                    "distance": assignment.total_distance,
                    "duration": assignment.estimated_duration
                })
        
        prompt = f"""
        Als erfahrener Dispatcher, analysiere folgende Fahrer-Zuordnungen und gib Empfehlungen:
        
        Zuordnungen: {json.dumps(assignment_summary, indent=2)}
        
        Berücksichtige:
        - Effizienz der Routen
        - Auslastung der Fahrzeuge
        - Zeitfenster der Kunden
        - Prioritäten der Aufträge
        
        Gib konkrete Empfehlungen für:
        1. Welche Zuordnungen sind optimal?
        2. Welche sollten überdacht werden?
        3. Gibt es bessere Alternativen?
        4. Kritische Zeitfenster oder Konflikte?
        
        Antworte strukturiert und praxisorientiert.
        """
        
        try:
            response = self.openai_client.chat.completions.create(
                model="gpt-4",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3
            )
            return response.choices[0].message.content
        except Exception as e:
            logging.error(f"Fehler bei LLM-Empfehlung: {e}")
            return "Fehler bei der Generierung von Empfehlungen."

# Service-Instanz
dispatch_service = DispatchService()

@app.post("/assign-orders")
async def assign_orders():
    """Hauptendpoint für Auftragszuordnung"""
    # Beispiel-Daten
    driver = Driver(
        driver_id="D001",
        name="Max Mustermann",
        current_location=(52.5200, 13.4050),  # Berlin
        vehicle_type="LKW",
        capacity_weight=7500.0,
        capacity_volume=50.0,
        working_hours_start="08:00",
        working_hours_end="18:00"
    )
    
    orders = [
        TransportOrder(
            order_id="O001",
            pickup_address="Berlin Mitte",
            delivery_address="Hamburg Hafen",
            pickup_coords=(52.5200, 13.4050),
            delivery_coords=(53.5511, 9.9937),
            cargo_type="Elektronik",
            weight=500.0,
            volume=5.0,
            pickup_time_window=("09:00", "11:00"),
            delivery_time_window=("14:00", "16:00"),
            priority="normal"
        )
    ]
    
    # Fahrer und Aufträge hinzufügen
    dispatch_service.add_driver(driver)
    for order in orders:
        dispatch_service.add_order(order)
    
    # Optimierung durchführen
    assignment = dispatch_service.solve_vehicle_routing(driver, orders)
    
    # LLM-Empfehlungen generieren
    recommendations = dispatch_service.generate_dispatch_recommendations([assignment])
    
    return {
        "assignment": assignment.dict(),
        "recommendations": recommendations
    }

@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "dispatch-routing"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8002)

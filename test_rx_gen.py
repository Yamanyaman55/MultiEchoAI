
import prescription_engine
import os

def test_generation():
    print("Testing Prescription Engine...")
    
    # Test Data
    name = "Test Hasta"
    diagnosis_risk = "Riskli" 
    risk_factors = ["Hipertansiyon", "Diyabet"]
    
    # Generate Plan
    plan = prescription_engine.generate_treatment_plan(name, diagnosis_risk, risk_factors)
    
    print("Plan Generated:")
    print(plan)
    
    assert plan['is_risk'] == True
    assert len(plan['medications']) > 0
    print("Logic Check Passed.")
    
    # Generate PDF
    pdf_bytes = prescription_engine.create_prescription_pdf(plan)
    
    with open("test_rx.pdf", "wb") as f:
        f.write(pdf_bytes)
        
    print(f"PDF Generated. Size: {len(pdf_bytes)} bytes")
    assert len(pdf_bytes) > 1000
    
    print("PDF Generation Check Passed.")

if __name__ == "__main__":
    test_generation()

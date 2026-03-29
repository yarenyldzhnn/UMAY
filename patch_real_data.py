import re

def patch_backend():
    with open("main.py", "r", encoding="utf-8") as f:
        content = f.read()
    
    new_route = """        except Exception as e:
            logger.error(f"Error fetching DONKI CME: {e}")
            return {"active": False, "error": str(e)}

@app.get("/api/active-regions")
async def get_active_regions():
    \"\"\"Fetches real-time Solar Region Summary (SRS) from NOAA text file.\"\"\"
    url = "https://services.swpc.noaa.gov/text/srs.txt"
    async with httpx.AsyncClient() as client:
        try:
            response = await client.get(url, timeout=10)
            if response.status_code == 200:
                lines = response.text.split('\\n')
                regions = []
                in_section = False
                for line in lines:
                    if line.startswith("I.  Regions"):
                        in_section = True
                        continue
                    if in_section and line.startswith("IA."):
                        break
                    
                    if in_section and line.strip() and not line.startswith("Nmbr"):
                        parts = line.split()
                        if len(parts) >= 8:
                            try:
                                ar_id = "AR" + parts[0]
                                loc = parts[1] # e.g. S17W55
                                
                                lat_sign = 1 if loc[0] == 'N' else -1
                                lat = int(loc[1:3]) * lat_sign
                                
                                lng_sign = 1 if loc[3] == 'W' else -1
                                lng = int(loc[4:6]) * lng_sign
                                
                                area = int(parts[3])
                                size = min(max(area / 15, 4), 16) # normalize size
                                
                                mag_type = parts[7]
                                color = "text-yellow-500"
                                bg = "bg-yellow-500"
                                if "Beta-Gamma" in mag_type:
                                    color = "text-orange-500"
                                    bg = "bg-orange-500"
                                if "Delta" in mag_type:
                                    color = "text-red-500"
                                    bg = "bg-red-500"
                                    
                                regions.append({
                                    "id": ar_id,
                                    "lat": lat,
                                    "lng": lng,
                                    "color": color,
                                    "bg": bg,
                                    "size": size,
                                    "mag_type": mag_type
                                })
                            except Exception as e:
                                continue # skip malformed lines
                                
                return sorted(regions, key=lambda x: x['size'], reverse=True)
        except Exception as e:
            logger.error(f"Error fetching active regions: {e}")
            return []
    return []"""

    if "@app.get(\"/api/active-regions\")" not in content:
        content = content.replace(
            """        except Exception as e:
            logger.error(f"Error fetching DONKI CME: {e}")
            return {"active": False, "error": str(e)}""", new_route)
        with open("main.py", "w", encoding="utf-8") as f:
            f.write(content)

def patch_frontend():
    with open("frontend/index.html", "r", encoding="utf-8") as f:
        content = f.read()

    old_map = """        // 6. Yeni Simülasyon: Helyografik Harita (Mock)
        const HeliographicMap = () => {
            const spots = [
                { id: 'AR3664', lat: 15, lng: -30, color: 'text-red-500', size: 10 },
                { id: 'AR3663', lat: -25, lng: 45, color: 'text-orange-500', size: 6 },
                { id: 'AR3665', lat: 5, lng: 10, color: 'text-yellow-500', size: 4 },
            ];"""
    
    new_map = """        // 6. Yeni Simülasyon: Helyografik Harita (Gerçek Zamanlı Veri)
        const HeliographicMap = () => {
            const [spots, setSpots] = useState([]);
            
            useEffect(() => {
                const fetchRegions = async () => {
                    try {
                        const res = await axios.get("http://localhost:8000/api/active-regions");
                        if(res.data && res.data.length > 0) {
                            setSpots(res.data.slice(0, 10)); // max 10 spots for ui
                        }
                    } catch (e) {
                         console.error("Failed to fetch active regions.", e);
                    }
                };
                fetchRegions();
                const interval = setInterval(fetchRegions, 60000); // 1 dk yenileme
                return () => clearInterval(interval);
            }, []);"""
    
    if "Gerçek Zamanlı Veri" not in content:
        # replace the functional part
        content = content.replace(old_map, new_map)
        
        # We also need to map bg colors properly since Tailwind won't dynamically compile them if we construct strings. 
        # But wait, tailwind cdn supports some dynamic classes if generated well, but styles are safer.
        content = content.replace("""<div key={s.id} className="absolute rounded-full bg-black/90 shadow-[0_0_6px_rgba(0,0,0,0.9)] animate-pulse" """,
         """<div key={s.id} className={`absolute rounded-full shadow-[0_0_6px_rgba(0,0,0,0.9)] animate-pulse ${s.bg || 'bg-black/90'}`} """)
         
        with open("frontend/index.html", "w", encoding="utf-8") as f:
            f.write(content)

if __name__ == "__main__":
    patch_backend()
    patch_frontend()

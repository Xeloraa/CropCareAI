"""Approximate city forecasts; no exact field location or treatment instructions."""
import json, math, time
from functools import lru_cache
from urllib.parse import urlencode
from urllib.request import urlopen

PLACES = {'nyaung-u': ('Nyaung-U',21.20,94.91), 'yangon': ('Yangon',16.84,96.17), 'mandalay': ('Mandalay',21.98,96.08), 'pathein': ('Pathein',16.78,94.73), 'bago': ('Bago',17.34,96.48), 'pyay': ('Pyay',18.82,95.22), 'taunggyi': ('Taunggyi',20.79,97.04)}
FIELDS = ['temperature_2m_max','temperature_2m_min','precipitation_sum','precipitation_probability_max']

def request_forecast(lat,lon):
    params=urlencode({'latitude':lat,'longitude':lon,'daily':','.join(FIELDS),'timezone':'Asia/Yangon','forecast_days':3})
    with urlopen('https://api.open-meteo.com/v1/forecast?'+params,timeout=5) as response:
        return json.loads(response.read(128000))

@lru_cache(maxsize=32)
def cached(place,bucket):
    name,lat,lon=PLACES[place]; data=request_forecast(lat,lon); daily=data['daily']; dates=daily['time']
    if not 1<=len(dates)<=3: raise ValueError('invalid dates')
    if any(len(daily[f])!=len(dates) for f in FIELDS): raise ValueError('invalid forecast')
    days=[]
    for i,date in enumerate(dates):
        row={'date':date}
        for f in FIELDS:
            v=daily[f][i]
            row[f]=v if isinstance(v,(int,float)) and math.isfinite(v) else None
        days.append(row)
    return {'place':name,'days':days,'source':'Open-Meteo','timezone':'Asia/Yangon','fetched_at':int(time.time()),'note':'City-level model forecast, not a field measurement or treatment recommendation.'}

def forecast(place):
    return cached(place,int(time.time()//900))

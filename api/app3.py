"""Run this instead of api.main to get the original endpoints plus the three-carrier,
photo, and Markowitz portfolio endpoints:  python -m uvicorn api.app3:app --reload --port 8000"""
from api.audio_solo import router as audio_solo_router
from api.main import app
from api.photo import router as photo_router
from api.portfolio import router as portfolio_router
from api.three import router as three_router
from api.video_solo import router as video_solo_router

app.include_router(three_router)
app.include_router(photo_router)
app.include_router(audio_solo_router)
app.include_router(video_solo_router)
app.include_router(portfolio_router)

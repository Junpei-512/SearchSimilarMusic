from django.urls import path
from . import views

app_name = 'music'

urlpatterns = [
    # ── Web UI ──
    path('', views.index, name='index'),
    path('upload/', views.upload_song, name='upload'),
    path('song/<int:song_id>/', views.song_detail, name='song_detail'),
    path('search/', views.search_by_file, name='search_by_file'),
    path('search/<int:song_id>/', views.search_by_id, name='search_by_id'),
    path('delete/<int:song_id>/', views.delete_song, name='delete_song'),

    # ── JSON API ──
    path('api/songs/', views.api_songs, name='api_songs'),
    path('api/search/', views.api_search_by_file, name='api_search_by_file'),
    path('api/search/<int:song_id>/', views.api_search_by_id, name='api_search_by_id'),
]

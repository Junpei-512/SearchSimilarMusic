from django.contrib import admin
from .models import Song


@admin.register(Song)
class SongAdmin(admin.ModelAdmin):
    """管理画面での楽曲表示設定"""
    list_display = ['title', 'artist', 'duration_display', 'has_features', 'created_at']
    list_filter = ['artist', 'created_at']
    search_fields = ['title', 'artist']
    readonly_fields = ['duration', 'feature_vector', 'created_at']

"""
楽曲類似度検索 - ビュー定義
Web UI と JSON API の両方を提供する
"""
import os
import tempfile
from django.shortcuts import render, get_object_or_404, redirect
from django.http import JsonResponse
from django.contrib import messages
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods

from .models import Song
from .forms import SongUploadForm, SearchByFileForm
from .audio_features import extract_features, features_to_vector, format_features_for_display
from .similarity import find_similar_songs


# ── Web UI ビュー ──────────────────────────────────────────

def index(request):
    """楽曲一覧ページ"""
    songs = Song.objects.all()
    return render(request, 'music/index.html', {'songs': songs})


def upload_song(request):
    """楽曲アップロード・登録ページ"""
    if request.method != 'POST':
        return render(request, 'music/upload.html', {'form': SongUploadForm()})

    form = SongUploadForm(request.POST, request.FILES)
    if not form.is_valid():
        return render(request, 'music/upload.html', {'form': form})

    song = form.save()

    try:
        # 保存した音声ファイルから特徴量を抽出してDBに保存
        features = extract_features(song.audio_file.path)
        song.duration = features['duration']
        song.feature_vector = {
            'chroma': features['chroma'],
            'mfcc': features['mfcc'],
            'spectral': features['spectral'],
        }
        song.save()
        messages.success(request, f'「{song.title}」を登録しました（特徴量抽出完了）')
    except Exception as e:
        messages.warning(request, f'登録は完了しましたが、特徴量の抽出に失敗しました: {e}')

    return redirect('music:index')


def search_by_id(request, song_id):
    """既存楽曲IDを使って類似曲を検索するページ"""
    song = get_object_or_404(Song, id=song_id)

    if not song.has_features():
        messages.error(request, 'この曲の特徴量が計算されていません。再登録してください。')
        return redirect('music:index')

    top_n = int(request.GET.get('top_n', 5))
    query_vec = features_to_vector(song.feature_vector)
    results = find_similar_songs(
        query_vec,
        Song.objects.all(),
        top_n=top_n,
        exclude_id=song.id,
    )

    return render(request, 'music/results.html', {
        'query_song': song,
        'results': results,
        'search_type': 'id',
        'top_n': top_n,
    })


def search_by_file(request):
    """音声ファイルをアップロードして類似曲を検索するページ"""
    if request.method != 'POST':
        return render(request, 'music/search.html', {'form': SearchByFileForm()})

    form = SearchByFileForm(request.POST, request.FILES)
    if not form.is_valid():
        return render(request, 'music/search.html', {'form': form})

    uploaded = request.FILES['audio_file']
    top_n = form.cleaned_data.get('top_n', 5)
    ext = os.path.splitext(uploaded.name)[1]
    tmp_path = None

    try:
        # 一時ファイルに書き出して特徴量を抽出 (DBには登録しない)
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            for chunk in uploaded.chunks():
                tmp.write(chunk)
            tmp_path = tmp.name

        features = extract_features(tmp_path)
        query_vec = features_to_vector(features)
        results = find_similar_songs(query_vec, Song.objects.all(), top_n=top_n)
    except Exception as e:
        messages.error(request, f'検索に失敗しました: {e}')
        return render(request, 'music/search.html', {'form': form})
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)

    return render(request, 'music/results.html', {
        'query_name': uploaded.name,
        'results': results,
        'search_type': 'file',
        'top_n': top_n,
    })


def song_detail(request, song_id):
    """楽曲詳細ページ - 再生プレーヤーと特徴量グラフを表示する"""
    song = get_object_or_404(Song, id=song_id)

    # json_script フィルタは Python オブジェクトを受け取るので dict のまま渡す
    # (json.dumps で文字列にすると二重エンコードになり JS で正しく読めない)
    features_data = None
    if song.has_features():
        try:
            features_data = format_features_for_display(song.feature_vector)
        except Exception:
            features_data = None

    return render(request, 'music/detail.html', {
        'song': song,
        'features_data': features_data,
    })


@require_http_methods(['POST'])
def delete_song(request, song_id):
    """楽曲を削除する"""
    song = get_object_or_404(Song, id=song_id)
    title = str(song)
    if song.audio_file:
        song.audio_file.delete(save=False)
    song.delete()
    messages.success(request, f'「{title}」を削除しました')
    return redirect('music:index')


# ── JSON API ──────────────────────────────────────────────

def api_songs(request):
    """楽曲一覧を返すAPI (GET)"""
    songs = Song.objects.values('id', 'title', 'artist', 'duration', 'created_at')
    return JsonResponse({'songs': list(songs)})


def api_search_by_id(request, song_id):
    """楽曲IDで類似曲を検索するAPI (GET)"""
    song = get_object_or_404(Song, id=song_id)
    if not song.has_features():
        return JsonResponse({'error': 'この曲の特徴量が計算されていません'}, status=400)

    top_n = int(request.GET.get('top_n', 5))
    query_vec = features_to_vector(song.feature_vector)
    results = find_similar_songs(
        query_vec, Song.objects.all(), top_n=top_n, exclude_id=song.id
    )

    data = [
        {'id': s.id, 'title': s.title, 'artist': s.artist, 'similarity': round(score, 4)}
        for s, score in results
    ]
    return JsonResponse({'query': {'id': song.id, 'title': song.title}, 'results': data})


@csrf_exempt
@require_http_methods(['POST'])
def api_search_by_file(request):
    """音声ファイルをアップロードして類似曲を検索するAPI (POST multipart/form-data)"""
    if 'audio_file' not in request.FILES:
        return JsonResponse({'error': 'audio_file フィールドが必要です'}, status=400)

    uploaded = request.FILES['audio_file']
    top_n = int(request.POST.get('top_n', 5))
    ext = os.path.splitext(uploaded.name)[1]
    tmp_path = None

    try:
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            for chunk in uploaded.chunks():
                tmp.write(chunk)
            tmp_path = tmp.name

        features = extract_features(tmp_path)
        query_vec = features_to_vector(features)
        results = find_similar_songs(query_vec, Song.objects.all(), top_n=top_n)

        data = [
            {'id': s.id, 'title': s.title, 'artist': s.artist, 'similarity': round(score, 4)}
            for s, score in results
        ]
        return JsonResponse({'file': uploaded.name, 'results': data})
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)

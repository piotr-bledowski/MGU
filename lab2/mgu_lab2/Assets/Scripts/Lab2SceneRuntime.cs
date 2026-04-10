using UnityEngine;
using UnityEngine.EventSystems;
using UnityEngine.UI;

public static class Lab2SceneRuntime
{
    public static void EnsureEventSystem()
    {
        if (Object.FindObjectOfType<EventSystem>() != null)
            return;
        var go = new GameObject("EventSystem");
        go.AddComponent<EventSystem>();
        go.AddComponent<StandaloneInputModule>();
    }

    /// <summary>
    /// When the only cameras render to RenderTextures, Unity's Game view shows "No cameras
    /// rendering". A no-op camera that clears the display removes that overlay; UI draws on top.
    /// </summary>
    public static void EnsureGameViewClearCamera()
    {
        if (GameObject.Find("Lab2_GameViewClearCamera") != null)
            return;
        var go = new GameObject("Lab2_GameViewClearCamera");
        var cam = go.AddComponent<Camera>();
        cam.clearFlags = CameraClearFlags.SolidColor;
        cam.backgroundColor = Color.black;
        cam.cullingMask = 0;
        cam.depth = -100;
        cam.allowHDR = false;
        cam.allowMSAA = false;
    }

    public static Font GetUiFont()
    {
        var f = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
        if (f != null)
            return f;
        try
        {
            return Font.CreateDynamicFontFromOSFont("Arial", 16);
        }
        catch
        {
            return null;
        }
    }

    public static Canvas CreateOverlayCanvas(string objectName)
    {
        var go = new GameObject(objectName);
        var canvas = go.AddComponent<Canvas>();
        canvas.renderMode = RenderMode.ScreenSpaceOverlay;
        var scaler = go.AddComponent<CanvasScaler>();
        scaler.uiScaleMode = CanvasScaler.ScaleMode.ScaleWithScreenSize;
        scaler.referenceResolution = new Vector2(1920, 1080);
        go.AddComponent<GraphicRaycaster>();
        EnsureEventSystem();
        return canvas;
    }

    public static Text CreateCornerText(Canvas canvas, string objectName, TextAnchor alignment)
    {
        var go = new GameObject(objectName);
        go.transform.SetParent(canvas.transform, false);
        var text = go.AddComponent<Text>();
        text.font = GetUiFont();
        text.fontSize = 22;
        text.color = Color.white;
        text.supportRichText = false;
        text.alignment = alignment;
        if (text.font == null)
            text.fontSize = 14;
        var rt = text.rectTransform;
        rt.anchorMin = new Vector2(0f, 1f);
        rt.anchorMax = new Vector2(0f, 1f);
        rt.pivot = new Vector2(0f, 1f);
        rt.anchoredPosition = new Vector2(16f, -16f);
        rt.sizeDelta = new Vector2(900f, 400f);
        return text;
    }

    public static RawImage CreateFullscreenRawImage(Transform parent, string objectName)
    {
        var go = new GameObject(objectName);
        go.transform.SetParent(parent, false);
        var raw = go.AddComponent<RawImage>();
        raw.color = Color.white;
        var rt = raw.rectTransform;
        rt.anchorMin = Vector2.zero;
        rt.anchorMax = Vector2.one;
        rt.offsetMin = Vector2.zero;
        rt.offsetMax = Vector2.zero;
        return raw;
    }

    /// <summary>
    /// Fullscreen RawImage showing the NN input RenderTexture (camera must render into that RT).
    /// Placed as first canvas child so labels/overlays drawn later stay on top.
    /// </summary>
    public static RawImage EnsureCameraFeedDisplay(Canvas canvas)
    {
        if (canvas == null)
            return null;
        var t = canvas.transform.Find("Lab2_CameraFeed");
        if (t != null)
        {
            var existing = t.GetComponent<RawImage>();
            if (existing != null)
            {
                existing.raycastTarget = false;
                return existing;
            }
        }

        var feed = CreateFullscreenRawImage(canvas.transform, "Lab2_CameraFeed");
        feed.raycastTarget = false;
        feed.transform.SetAsFirstSibling();
        return feed;
    }
}

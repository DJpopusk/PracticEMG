using UnityEngine;
using System.Net;
using System.Net.Sockets;
using System.Threading;
using System.Text;
using System.Collections.Generic;

// Готовое робо-ТЕЛО + приём распознавания по UDP.
// Пустой GameObject -> повесить скрипт -> Play. Тело строится само из примитивов.
// Активная (правая) рука повторяет жест, левая — расслаблена, торс качается по акселерометру.
[ExecuteAlways]   // робот собирается и виден в сцене БЕЗ Play (в режиме редактирования)
public class RobotBodyReceiver : MonoBehaviour
{
    [Header("Сеть")]
    public int port = 5005;

    [Header("Вид")]
    public Color bodyColor = new Color(0.85f, 0.87f, 0.9f);   // светлый металл
    public Color accentColor = new Color(1f, 0.45f, 0f);      // оранжевые акценты
    public Color jointColor = new Color(0.13f, 0.13f, 0.16f);
    public float smooth = 6f;

    [Header("Позы активной руки (shoulderX, shoulderZ, elbowX) — можно крутить на лету")]
    public Vector3 poseRest    = new Vector3(0, 0, 0);
    public Vector3 poseCurl    = new Vector3(0, 0, 105);   // сгибание в локте
    public Vector3 poseLateral = new Vector3(0, 90, 10);   // отведение в сторону (плечо-Z = abduction)
    public Vector3 posePress   = new Vector3(155, 0, 10);  // рука вперёд-вверх

    Transform torsoSway, rShoulder, rElbow, lShoulder, lElbow;
    TextMesh label;
    Material accentMat;
    bool urp;
    string colorProp = "_Color";   // _BaseColor в URP

    // «электроды-лампы» по 8 каналам EMG
    Transform[] lamps;
    Material[] lampMats;
    float[] intensity = new float[8];
    readonly List<Transform> faceCam = new List<Transform>();   // подписи, всегда к камере
    // градиент: синий -> зелёный -> жёлтый -> оранжевый -> красный
    static readonly Color[] STOPS = {
        new Color(0f, 0.3f, 1f), new Color(0f, 1f, 0.3f), new Color(1f, 1f, 0f),
        new Color(1f, 0.5f, 0f), new Color(1f, 0f, 0f)
    };

    readonly object gate = new object();
    string curLabel = "rest"; float conf = 0f; bool off = false; float prog = 0f; int latMs = 0; Vector3 grav = Vector3.down;
    TextMesh latLabel;

    UdpClient client; Thread thread; volatile bool running;

    void OnEnable()
    {
        EnsureBuilt();
        // сеть/поток — только в Play (в редакторе не слушаем UDP и не анимируем)
        if (Application.isPlaying)
        {
            client = new UdpClient(port);
            running = true;
            thread = new Thread(Listen) { IsBackground = true };
            thread.Start();
            Debug.Log($"RobotBodyReceiver: слушаю UDP :{port}");
        }
    }

    // Reset() вызывается Unity при ДОБАВЛЕНИИ компонента в редакторе (и по «Reset» в меню) —
    // это надёжный хук, чтобы робот собрался сразу, даже если OnEnable в эдиторе не сработал.
    void Reset()
    {
        EnsureBuilt();
    }

    // Собрать, если ещё не собран; переиспользовать, если уже есть. Полусобранное/битое — пересобрать.
    void EnsureBuilt()
    {
        try
        {
            if (transform.Find("TorsoSway") != null) Wire();
            else BuildBody();
        }
        catch
        {
            ClearRobot();
            BuildBody();
        }
    }

    void OnDisable()
    {
        running = false;
        if (client != null) { client.Close(); client = null; }
    }

    // === редактируемый робот: собрать/удалить прямо в сцене (без Play) ===
    // Правый клик по компоненту RobotBodyReceiver в Inspector -> выбрать пункт.
    [ContextMenu("Собрать робота в сцене")]
    void BuildInEditor()
    {
        ClearRobot();
        BuildBody();
    }

    [ContextMenu("Удалить робота из сцены")]
    void ClearRobot()
    {
        foreach (string n in new[] { "TorsoSway", "Base", "Pelvis", "Latency" })
        {
            var x = transform.Find(n);
            if (x) DestroyImmediate(x.gameObject);
        }
    }

    // переиспользовать уже собранного (в редакторе) робота: найти суставы/лампы по имени
    void Wire()
    {
        torsoSway = transform.Find("TorsoSway");
        rShoulder = torsoSway.Find("R_Shoulder"); rElbow = rShoulder.Find("R_Elbow");
        lShoulder = torsoSway.Find("L_Shoulder"); lElbow = lShoulder.Find("L_Elbow");
        lamps = new Transform[8]; lampMats = new Material[8];
        for (int i = 0; i < 8; i++)
        {
            lamps[i] = torsoSway.Find($"EMG{i + 1}");
            lampMats[i] = lamps[i].GetComponent<Renderer>().sharedMaterial;
        }
        var acc = torsoSway.Find("ChestAccent");
        if (acc) accentMat = acc.GetComponent<Renderer>().sharedMaterial;
        var lbl = torsoSway.Find("Label"); if (lbl) label = lbl.GetComponent<TextMesh>();
        var lat = transform.Find("Latency"); if (lat) latLabel = lat.GetComponent<TextMesh>();
        faceCam.Clear();
        foreach (var tm in GetComponentsInChildren<TextMesh>(true)) faceCam.Add(tm.transform);
    }

    // ---------- построение тела ----------
    void BuildBody()
    {
        Material body = MakeMat(bodyColor, 0.7f, 0.6f);
        Material joint = MakeMat(jointColor, 0.9f, 0.5f);
        accentMat = MakeMat(accentColor, 0.5f, 0.7f);

        // основание + таз
        Cyl("Base", transform, new Vector3(0, 0.1f, 0), new Vector3(2.4f, 0.1f, 2.4f), joint);
        Box("Pelvis", transform, new Vector3(0, 1.0f, 0), new Vector3(1.3f, 0.7f, 0.8f), body);

        // качающийся торс
        torsoSway = new GameObject("TorsoSway").transform;
        torsoSway.SetParent(transform); torsoSway.localPosition = new Vector3(0, 1.35f, 0);

        Box("Chest", torsoSway, new Vector3(0, 0.8f, 0), new Vector3(1.7f, 1.6f, 0.9f), body);
        Box("ChestAccent", torsoSway, new Vector3(0, 0.9f, -0.46f), new Vector3(0.6f, 0.9f, 0.05f), accentMat);

        // шея + голова (лицо к камере: -z)
        Cyl("Neck", torsoSway, new Vector3(0, 1.7f, 0), new Vector3(0.4f, 0.2f, 0.4f), joint);
        Box("Head", torsoSway, new Vector3(0, 2.2f, 0), new Vector3(0.9f, 0.8f, 0.9f), body);
        Box("Visor", torsoSway, new Vector3(0, 2.25f, -0.42f), new Vector3(0.7f, 0.25f, 0.08f), accentMat);

        // руки
        BuildArm("R", +1f, body, joint, out rShoulder, out rElbow);
        BuildArm("L", -1f, body, joint, out lShoulder, out lElbow);

        // подпись над головой
        GameObject go = new GameObject("Label");
        go.transform.SetParent(torsoSway); go.transform.localPosition = new Vector3(0, 3.1f, 0);
        go.transform.localScale = Vector3.one * 0.35f;
        label = go.AddComponent<TextMesh>();
        label.anchor = TextAnchor.MiddleCenter; label.alignment = TextAlignment.Center;
        label.fontSize = 64; label.characterSize = 0.2f; label.color = Color.white;
        faceCam.Add(go.transform);

        // задержка — большими цифрами сбоку
        GameObject lg = new GameObject("Latency");
        lg.transform.SetParent(transform); lg.transform.localPosition = new Vector3(4.5f, 4.2f, 0);
        lg.transform.localScale = Vector3.one * 0.7f;
        latLabel = lg.AddComponent<TextMesh>();
        latLabel.anchor = TextAnchor.MiddleCenter; latLabel.alignment = TextAlignment.Center;
        latLabel.fontSize = 72; latLabel.characterSize = 0.2f; latLabel.color = new Color(1f, 0.9f, 0.3f);
        faceCam.Add(lg.transform);

        BuildLamps();
    }

    void BuildLamps()
    {
        // 8 EMG-электродов (светятся по интенсивности). Привязка к мышцам — по ПРОЗВОНКЕ
        // (ground truth): 1-2 грудная, 3-4 дельта, 5-6 бицепс, 7-8 широч./трицепс (спина).
        // Перёд = z<0 (сторона камеры), спина = z>0.
        Vector3[] emgPos = {
            new Vector3(-0.42f, 1.1f,  -0.5f),  // 1 большая грудная (центр груди)
            new Vector3( 0.42f, 1.1f,  -0.5f),  // 2 большая грудная
            new Vector3(-1.05f, 1.4f,  -0.2f),  // 3 дельта (плечо)
            new Vector3( 1.05f, 1.4f,  -0.2f),  // 4 дельта
            new Vector3(-1.15f, 0.55f, -0.2f),  // 5 бицепс (у руки)
            new Vector3( 1.15f, 0.55f, -0.2f),  // 6 бицепс
            new Vector3( 0.5f,  0.95f,  0.5f),  // 7 широчайшая/трицепс (спина, правая)
            new Vector3(-0.5f,  0.95f,  0.5f),  // 8 широчайшая/трицепс (спина, левая)
        };
        string[] emgName = { "1 грудь", "2 грудь", "3 дельта", "4 дельта",
                             "5 бицепс", "6 бицепс", "7 шир/трц", "8 шир/трц" };
        lamps = new Transform[8];
        lampMats = new Material[8];
        for (int i = 0; i < 8; i++)
        {
            Material m = MakeLampMat();
            lamps[i] = Sphere($"EMG{i + 1}", torsoSway, emgPos[i], 0.26f, m);
            lampMats[i] = m;
            AddTag(lamps[i], emgName[i], emgPos[i].z < 0 ? -0.4f : 0.4f);
        }

        // 4 предположительно АКСЕЛЕРОМЕТР/служебные (не светятся, статичные метки)
        Vector3[] accPos = {
            new Vector3(-0.15f, 0.25f, 0.5f),   // АКС внутр (у блока, низ спины)
            new Vector3( 0.15f, 0.25f, 0.5f),   // АКС внеш
            new Vector3(-0.5f, 0.35f, -0.5f),   // референс (низ перёд)
            new Vector3( 0.5f, 0.35f, -0.5f),   // референс
        };
        string[] accName = { "АКС вн", "АКС внеш", "реф", "реф" };
        for (int i = 0; i < 4; i++)
        {
            Color col = i < 2 ? new Color(0.2f, 0.7f, 0.9f) : new Color(0.45f, 0.45f, 0.45f);
            Material m = MakeMat(col, 0.6f, 0.5f);
            Transform t = Sphere($"ACC{i + 1}", torsoSway, accPos[i], 0.22f, m);
            AddTag(t, accName[i], accPos[i].z < 0 ? -0.35f : 0.35f);
        }
    }

    // текстовая подпись у маркера (билборд к камере)
    void AddTag(Transform marker, string text, float zoff)
    {
        GameObject go = new GameObject("Tag");
        go.transform.SetParent(marker);
        go.transform.localPosition = new Vector3(0f, 0f, zoff);
        go.transform.localScale = Vector3.one * 0.5f;
        TextMesh tm = go.AddComponent<TextMesh>();
        tm.text = text; tm.anchor = TextAnchor.MiddleCenter; tm.alignment = TextAlignment.Center;
        tm.fontSize = 40; tm.characterSize = 0.1f; tm.color = Color.white;
        faceCam.Add(go.transform);
    }

    Material MakeLampMat()
    {
        Shader sh = Shader.Find("Universal Render Pipeline/Lit");
        if (sh == null) sh = Shader.Find("Standard");
        Material m = new Material(sh);
        m.EnableKeyword("_EMISSION");
        m.globalIlluminationFlags = MaterialGlobalIlluminationFlags.RealtimeEmissive;
        return m;
    }

    Color Grad(float t)
    {
        t = Mathf.Clamp01(t);
        float f = t * (STOPS.Length - 1);
        int i = Mathf.FloorToInt(f);
        if (i >= STOPS.Length - 1) return STOPS[STOPS.Length - 1];
        return Color.Lerp(STOPS[i], STOPS[i + 1], f - i);
    }

    void BuildArm(string tag, float side, Material body, Material joint, out Transform shoulder, out Transform elbow)
    {
        Sphere($"{tag}_ShoulderJoint", torsoSway, new Vector3(side * 1.05f, 1.45f, 0), 0.5f, joint);
        shoulder = new GameObject($"{tag}_Shoulder").transform;
        shoulder.SetParent(torsoSway); shoulder.localPosition = new Vector3(side * 1.05f, 1.45f, 0);

        Link("UpperArm", shoulder, 1.4f, 0.34f, body);            // висит вниз
        elbow = new GameObject($"{tag}_Elbow").transform;
        elbow.SetParent(shoulder); elbow.localPosition = new Vector3(0, -1.4f, 0);
        Sphere($"{tag}_ElbowJoint", elbow, Vector3.zero, 0.36f, joint);
        Link("Forearm", elbow, 1.3f, 0.28f, body);

        Transform wrist = new GameObject($"{tag}_Wrist").transform;
        wrist.SetParent(elbow); wrist.localPosition = new Vector3(0, -1.3f, 0);
        Box($"{tag}_Hand", wrist, new Vector3(0, -0.15f, 0), new Vector3(0.32f, 0.4f, 0.2f), joint);
    }

    // звено, свисающее вниз (-Y) от пивота: длина L
    Transform Link(string n, Transform parent, float L, float r, Material m)
    {
        Transform t = Cyl(n, parent, new Vector3(0, -L / 2f, 0), new Vector3(r, L / 2f, r), m);
        return t;
    }

    // ---------- UDP ----------
    void Listen()
    {
        var ep = new IPEndPoint(IPAddress.Any, port);
        while (running)
        {
            try
            {
                byte[] data = client.Receive(ref ep);
                Msg m = JsonUtility.FromJson<Msg>(Encoding.UTF8.GetString(data));
                lock (gate)
                {
                    curLabel = m.label; conf = m.conf; off = m.off; prog = m.prog; latMs = m.lat;
                    if (m.grav != null && m.grav.Length == 3)
                        grav = new Vector3(m.grav[0], m.grav[1], m.grav[2]);
                    if (m.inten != null && m.inten.Length == intensity.Length)
                        System.Array.Copy(m.inten, intensity, intensity.Length);
                }
            }
            catch { }
        }
    }

    // ---------- анимация ----------
    void Update()
    {
        if (!Application.isPlaying) return;   // в редакторе робот статичен (его правят вручную)
        string l; float c; bool o; float pr; int lm; Vector3 g; float[] inten;
        lock (gate) { l = curLabel; c = conf; o = off; pr = prog; lm = latMs; g = grav; inten = (float[])intensity.Clone(); }

        // электроды-лампы: цвет и свечение по интенсивности канала
        if (lampMats != null)
            for (int i = 0; i < lampMats.Length; i++)
            {
                Color col = Grad(inten[i]);
                lampMats[i].SetColor(colorProp, col);
                lampMats[i].SetColor("_EmissionColor", col * (0.2f + inten[i] * 2.5f));
            }

        // метка вида "curl_right" / "lateral_left"; отделяем движение и сторону
        string move = l, side = "right";
        int us = l.IndexOf('_');
        if (us > 0) { move = l.Substring(0, us); side = l.Substring(us + 1); }
        bool isRest = o || move == "rest";
        bool left = side == "left";

        // поза = интерполяция покой -> полная поза по прогрессу (рука поднимается и возвращается)
        Vector3 full = isRest ? poseRest : PoseFor(move);
        Vector3 pose = Vector3.Lerp(poseRest, full, isRest ? 0f : Mathf.Clamp01(pr));

        // активная рука — по стороне метки; вторая рука в покое
        // плечо: pose.x = наклон вперёд (X), pose.y = отведение вбок (Z/roll); у левой отведение зеркалим
        Vector3 rp = (!isRest && !left) ? pose : poseRest;
        Vector3 lp = (!isRest && left) ? pose : poseRest;
        rShoulder.localRotation = Quaternion.Slerp(rShoulder.localRotation, Quaternion.Euler(rp.x, 0f, rp.y), Time.deltaTime * smooth);
        rElbow.localRotation = Quaternion.Slerp(rElbow.localRotation, Quaternion.Euler(rp.z, 0, 0), Time.deltaTime * smooth);
        lShoulder.localRotation = Quaternion.Slerp(lShoulder.localRotation, Quaternion.Euler(lp.x, 0f, -lp.y), Time.deltaTime * smooth);
        lElbow.localRotation = Quaternion.Slerp(lElbow.localRotation, Quaternion.Euler(lp.z, 0, 0), Time.deltaTime * smooth);

        // лёгкое качание торса по акселерометру (слабое, чтобы не заваливался)
        float lean = Mathf.Clamp(g.x, -1f, 1f) * 4f;
        float pitch = Mathf.Clamp(g.z, -1f, 1f) * 3f;
        torsoSway.localRotation = Quaternion.Slerp(torsoSway.localRotation, Quaternion.Euler(pitch, 0, lean), Time.deltaTime * 2f);

        if (accentMat != null)
            accentMat.SetColor(colorProp, o ? Color.gray : Color.Lerp(accentColor * 0.4f, accentColor, c));
        if (label != null)
            label.text = o ? "МАЙКА СНЯТА" : $"{l}\n{c:P0}";
        if (latLabel != null)
            latLabel.text = $"{lm} мс";

        // подписи всегда лицом к камере (без зеркала)
        Camera cam = Camera.main;
        if (cam != null)
            for (int i = 0; i < faceCam.Count; i++)
                faceCam[i].rotation = Quaternion.LookRotation(faceCam[i].position - cam.transform.position);
    }

    Vector3 PoseFor(string l)
    {
        switch (l)
        {
            case "curl": return poseCurl;
            case "lateral": return poseLateral;
            case "press": return posePress;
            default: return poseRest;
        }
    }

    // ---------- утилиты ----------
    Transform Cyl(string n, Transform p, Vector3 pos, Vector3 s, Material m) => Prim(PrimitiveType.Cylinder, n, p, pos, s, m);
    Transform Box(string n, Transform p, Vector3 pos, Vector3 s, Material m) => Prim(PrimitiveType.Cube, n, p, pos, s, m);
    Transform Sphere(string n, Transform p, Vector3 pos, float d, Material m) => Prim(PrimitiveType.Sphere, n, p, pos, Vector3.one * d, m);

    Transform Prim(PrimitiveType t, string n, Transform parent, Vector3 localPos, Vector3 localScale, Material m)
    {
        GameObject go = GameObject.CreatePrimitive(t);
        go.name = n;
        var col = go.GetComponent<Collider>();
        if (Application.isPlaying) Destroy(col); else DestroyImmediate(col);
        go.transform.SetParent(parent);
        go.transform.localPosition = localPos;
        go.transform.localScale = localScale;
        go.GetComponent<Renderer>().sharedMaterial = m;
        return go.transform;
    }

    Material MakeMat(Color c, float metallic, float smoothness)
    {
        // работает и на URP (Unity 6+), и на старом Built-in
        Shader sh = Shader.Find("Universal Render Pipeline/Lit");
        urp = sh != null;
        if (!urp) sh = Shader.Find("Standard");
        colorProp = urp ? "_BaseColor" : "_Color";
        Material m = new Material(sh);
        m.SetColor(colorProp, c);
        m.SetFloat("_Metallic", metallic);
        m.SetFloat(urp ? "_Smoothness" : "_Glossiness", smoothness);
        return m;
    }

    void OnDestroy() { running = false; if (client != null) client.Close(); }

    [System.Serializable]
    class Msg { public string label; public float conf; public bool off; public float prog; public int lat; public float[] grav; public float[] inten; }
}

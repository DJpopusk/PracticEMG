using UnityEngine;
using System.Net;
using System.Net.Sockets;
using System.Threading;
using System.Text;

// Готовая роборука + приём распознавания по UDP.
// Использование: пустой GameObject -> повесить этот скрипт -> Play.
// Рука строится сама из примитивов, никаких моделей не нужно.
public class RobotArmReceiver : MonoBehaviour
{
    [Header("Сеть")]
    public int port = 5005;

    [Header("Вид")]
    public Color armColor = new Color(1f, 0.45f, 0f);   // индустриальный оранжевый
    public Color jointColor = new Color(0.15f, 0.15f, 0.17f);
    public float smooth = 6f;                            // плавность движения суставов

    // суставы
    Transform shoulder, elbow, baseYaw;
    TextMesh label;
    Material bodyMat;
    bool urp;
    string colorProp = "_Color";   // _BaseColor в URP

    // целевые углы суставов (shoulderX, shoulderZ, elbowX) по жестам
    static readonly Vector3 POSE_REST    = new Vector3(8, 0, 12);
    static readonly Vector3 POSE_CURL    = new Vector3(8, 0, 115);   // сгибание в локте
    static readonly Vector3 POSE_LATERAL = new Vector3(0, 85, 12);   // отведение в сторону
    static readonly Vector3 POSE_PRESS   = new Vector3(75, 0, 6);    // рука вперёд-вверх

    // состояние из UDP
    readonly object gate = new object();
    string curLabel = "rest";
    float conf = 0f;
    bool off = false;
    Vector3 grav = Vector3.down;

    UdpClient client;
    Thread thread;
    volatile bool running;

    void Start()
    {
        BuildArm();
        BuildLabel();
        client = new UdpClient(port);
        running = true;
        thread = new Thread(Listen) { IsBackground = true };
        thread.Start();
        Debug.Log($"RobotArmReceiver: слушаю UDP :{port}");
    }

    // ---------- построение руки ----------
    void BuildArm()
    {
        bodyMat = MakeMat(armColor, 0.6f, 0.7f);
        Material jm = MakeMat(jointColor, 0.9f, 0.5f);

        // основание
        Transform basePlate = Cyl("Base", transform, new Vector3(0, 0.1f, 0), new Vector3(2.2f, 0.1f, 2.2f), jm);
        baseYaw = new GameObject("BaseYaw").transform;
        baseYaw.SetParent(transform); baseYaw.localPosition = new Vector3(0, 0.2f, 0);

        Cyl("Column", baseYaw, new Vector3(0, 0.6f, 0), new Vector3(0.9f, 0.6f, 0.9f), bodyMat);
        Sphere("ShoulderJoint", baseYaw, new Vector3(0, 1.2f, 0), 0.7f, jm);

        // плечо (вращается)
        shoulder = new GameObject("Shoulder").transform;
        shoulder.SetParent(baseYaw); shoulder.localPosition = new Vector3(0, 1.2f, 0);
        Cyl("UpperArm", shoulder, new Vector3(0, 1.0f, 0), new Vector3(0.55f, 1.0f, 0.55f), bodyMat);

        // локоть (вращается)
        elbow = new GameObject("Elbow").transform;
        elbow.SetParent(shoulder); elbow.localPosition = new Vector3(0, 2.0f, 0);
        Sphere("ElbowJoint", elbow, Vector3.zero, 0.55f, jm);
        Cyl("Forearm", elbow, new Vector3(0, 0.9f, 0), new Vector3(0.42f, 0.9f, 0.42f), bodyMat);

        // кисть/схват
        Transform wrist = new GameObject("Wrist").transform;
        wrist.SetParent(elbow); wrist.localPosition = new Vector3(0, 1.8f, 0);
        Box("Palm", wrist, Vector3.zero, new Vector3(0.5f, 0.3f, 0.6f), jm);
        Box("Finger1", wrist, new Vector3(0.18f, 0.35f, 0), new Vector3(0.12f, 0.4f, 0.5f), bodyMat);
        Box("Finger2", wrist, new Vector3(-0.18f, 0.35f, 0), new Vector3(0.12f, 0.4f, 0.5f), bodyMat);

        shoulder.localEulerAngles = POSE_REST.x * Vector3.right + POSE_REST.y * Vector3.up + new Vector3(0, 0, POSE_REST.z);
    }

    void BuildLabel()
    {
        GameObject go = new GameObject("Label");
        go.transform.SetParent(transform);
        go.transform.localPosition = new Vector3(0, 5.5f, 0);
        go.transform.localScale = Vector3.one * 0.4f;
        label = go.AddComponent<TextMesh>();
        label.anchor = TextAnchor.MiddleCenter;
        label.alignment = TextAlignment.Center;
        label.fontSize = 64; label.characterSize = 0.2f; label.color = Color.white;
    }

    // ---------- приём UDP ----------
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
                    curLabel = m.label; conf = m.conf; off = m.off;
                    if (m.grav != null && m.grav.Length == 3)
                        grav = new Vector3(m.grav[0], m.grav[1], m.grav[2]);
                }
            }
            catch { }
        }
    }

    // ---------- анимация ----------
    void Update()
    {
        string l; float c; bool o; Vector3 g;
        lock (gate) { l = curLabel; c = conf; o = off; g = grav; }

        Vector3 pose = o ? POSE_REST : PoseFor(l);
        Quaternion sTarget = Quaternion.Euler(pose.x, pose.y, pose.z);
        Quaternion eTarget = Quaternion.Euler(pose.z, 0, 0);   // локоть по 3-й компоненте
        shoulder.localRotation = Quaternion.Slerp(shoulder.localRotation, sTarget, Time.deltaTime * smooth);
        elbow.localRotation = Quaternion.Slerp(elbow.localRotation, eTarget, Time.deltaTime * smooth);

        // лёгкое «дыхание» всей установки по акселерометру
        float yaw = Mathf.Clamp(g.x, -1f, 1f) * 20f;
        baseYaw.localRotation = Quaternion.Slerp(baseYaw.localRotation, Quaternion.Euler(0, yaw, 0), Time.deltaTime * 3f);

        // цвет тела: серый если майка снята, иначе тускнеет при низкой уверенности
        if (bodyMat != null)
            bodyMat.SetColor(colorProp, o ? Color.gray : Color.Lerp(armColor * 0.5f, armColor, c));

        if (label != null)
            label.text = o ? "майка снята" : $"{l}\n{c:P0}";
    }

    Vector3 PoseFor(string l)
    {
        switch (l)
        {
            case "curl": return POSE_CURL;
            case "lateral": return POSE_LATERAL;
            case "press": return POSE_PRESS;
            default: return POSE_REST;
        }
    }

    // ---------- утилиты построения ----------
    Transform Cyl(string n, Transform p, Vector3 pos, Vector3 scale, Material m) => Prim(PrimitiveType.Cylinder, n, p, pos, scale, m);
    Transform Box(string n, Transform p, Vector3 pos, Vector3 scale, Material m) => Prim(PrimitiveType.Cube, n, p, pos, scale, m);
    Transform Sphere(string n, Transform p, Vector3 pos, float d, Material m) => Prim(PrimitiveType.Sphere, n, p, pos, Vector3.one * d, m);

    Transform Prim(PrimitiveType t, string n, Transform parent, Vector3 localPos, Vector3 localScale, Material m)
    {
        GameObject go = GameObject.CreatePrimitive(t);
        go.name = n;
        Destroy(go.GetComponent<Collider>());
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
    class Msg { public string label; public float conf; public bool off; public float[] grav; }
}

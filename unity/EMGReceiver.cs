using UnityEngine;
using System.Net;
using System.Net.Sockets;
using System.Threading;
using System.Text;

// Приём распознавания из Python по UDP и визуализация в реальном времени.
// Повесь на пустой GameObject, укажи Arm (объект руки) и Label (3D-текст, опционально).
public class EMGReceiver : MonoBehaviour
{
    [Header("Сеть")]
    public int port = 5005;

    [Header("Визуализация")]
    public Transform arm;          // объект руки — крутится по акселерометру
    public TextMesh label;         // текст текущего жеста (опц.)
    public float smooth = 10f;     // плавность поворота

    // маппинг осей сенсора -> оси Unity (подстрой под свою модель)
    public Vector3 axisScale = new Vector3(1f, 1f, 1f);

    UdpClient client;
    Thread thread;
    volatile bool running;

    // общее состояние между потоком приёма и Update
    readonly object gate = new object();
    string curLabel = "—";
    float conf = 0f;
    bool off = false;
    Vector3 grav = Vector3.down;

    void Start()
    {
        client = new UdpClient(port);
        running = true;
        thread = new Thread(Listen) { IsBackground = true };
        thread.Start();
        Debug.Log($"EMGReceiver слушает UDP :{port}");
    }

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
                    curLabel = m.label;
                    conf = m.conf;
                    off = m.off;
                    if (m.grav != null && m.grav.Length == 3)
                        grav = new Vector3(m.grav[0] * axisScale.x,
                                           m.grav[1] * axisScale.y,
                                           m.grav[2] * axisScale.z);
                }
            }
            catch { /* сокет закрыт или битый пакет — игнор */ }
        }
    }

    void Update()
    {
        Vector3 g; string l; float c; bool o;
        lock (gate) { g = grav; l = curLabel; c = conf; o = off; }

        if (arm != null && g.sqrMagnitude > 0.01f)
        {
            // поворачиваем руку так, чтобы её локальный "вниз" совпал с гравитацией сенсора
            Quaternion target = Quaternion.FromToRotation(Vector3.down, g.normalized);
            arm.rotation = Quaternion.Slerp(arm.rotation, target, Time.deltaTime * smooth);
        }

        if (label != null)
            label.text = o ? "майка снята" : $"{l}  ({c:P0})";
    }

    void OnDestroy()
    {
        running = false;
        if (client != null) client.Close();
    }

    // структура пакета из Python (JsonUtility игнорирует лишнее поле probs)
    [System.Serializable]
    class Msg
    {
        public string label;
        public float conf;
        public bool off;
        public float[] grav;
    }
}

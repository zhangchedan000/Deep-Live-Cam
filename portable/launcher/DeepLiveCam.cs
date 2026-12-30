// Desktop launcher of the installed app: starts the bundled Python without a
// console window. Compiled by build_portable.ps1 with the .NET Framework C#
// compiler that ships with Windows, so it stays C# 5.
using System;
using System.Diagnostics;
using System.IO;
using System.Text;
using System.Windows.Forms;

static class Launcher
{
    [STAThread]
    static int Main(string[] args)
    {
        string dir = AppDomain.CurrentDomain.BaseDirectory;
        string python = Path.Combine(dir, "python", "pythonw.exe");
        string script = Path.Combine(dir, "run.py");
        if (!File.Exists(python) || !File.Exists(script))
        {
            MessageBox.Show(
                "\u7A0B\u5E8F\u6587\u4EF6\u4E0D\u5B8C\u6574\uFF0C\u8BF7\u91CD\u65B0\u5B89\u88C5\u3002\n" +
                (File.Exists(python) ? script : python),
                "Deep-Live-Cam", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
        StringBuilder line = new StringBuilder();
        line.Append(Quote(script)).Append(" --execution-provider cuda --lang zh");
        foreach (string arg in args)
        {
            line.Append(' ').Append(Quote(arg));
        }
        ProcessStartInfo info = new ProcessStartInfo(python, line.ToString());
        info.WorkingDirectory = dir;
        info.UseShellExecute = false;
        try
        {
            Process.Start(info);
        }
        catch (Exception e)
        {
            MessageBox.Show(e.Message, "Deep-Live-Cam", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
        return 0;
    }

    static string Quote(string arg)
    {
        return "\"" + arg.Replace("\"", "\\\"") + "\"";
    }
}

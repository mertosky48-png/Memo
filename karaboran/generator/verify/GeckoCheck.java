package verify;

import com.google.gson.*;
import com.mojang.blaze3d.vertex.PoseStack;
import java.io.*;
import java.nio.file.*;
import java.util.*;
import org.joml.Matrix4f;
import org.joml.Vector3f;
import software.bernie.geckolib.animation.*;
import software.bernie.geckolib.animation.keyframe.*;
import software.bernie.geckolib.cache.object.*;
import software.bernie.geckolib.loading.json.raw.Model;
import software.bernie.geckolib.loading.json.typeadapter.KeyFramesAdapter;
import software.bernie.geckolib.loading.math.MathValue;
import software.bernie.geckolib.loading.object.*;
import software.bernie.geckolib.util.RenderUtil;

/** Loads the delivered files with GeckoLib's own loader, poses the model like GeckoLib does and dumps every vertex. */
public class GeckoCheck {
    static double at(List<Keyframe<MathValue>> f, double tick) {
        double total = 0;
        for (Keyframe<MathValue> k : f) { total += k.length(); if (total > tick) return EasingType.lerpWithOverride(new AnimationPoint(k, tick - (total - k.length()), k.length(), k.startValue().get(), k.endValue().get()), null); }
        return f.get(f.size() - 1).endValue().get();
    }
    static void walk(GeoBone b, PoseStack ps, Map<String, byte[]> sink, int[] n) throws IOException {
        ps.pushPose(); RenderUtil.prepMatrixForBone(ps, b); ByteArrayOutputStream mem = new ByteArrayOutputStream(); DataOutputStream out = new DataOutputStream(mem);
        for (GeoCube c : b.getCubes()) { ps.pushPose(); RenderUtil.translateToPivotPoint(ps, c); RenderUtil.rotateMatrixAroundCube(ps, c); RenderUtil.translateAwayFromPivotPoint(ps, c); Matrix4f m = ps.last().pose();
            for (GeoQuad q : c.quads()) { if (q == null) continue; n[0]++; for (GeoVertex v : q.vertices()) { Vector3f p = m.transformPosition(v.position(), new Vector3f()); out.writeFloat(p.x * 16); out.writeFloat(p.y * 16); out.writeFloat(p.z * 16); out.writeFloat(v.texU()); out.writeFloat(v.texV()); } } ps.popPose(); }
        sink.put(b.getName(), mem.toByteArray()); // GeckoLib keeps children in a hash map, so vertices are filed by bone name
        for (GeoBone c : b.getChildBones()) walk(c, ps, sink, n);
        ps.popPose();
    }
    static void all(GeoBone b, Map<String, GeoBone> m) { m.put(b.getName(), b); for (GeoBone c : b.getChildBones()) all(c, m); }
    public static void main(String[] a) throws Exception {
        Path dir = Path.of(a[0]); JsonArray jobs = JsonParser.parseString(Files.readString(Path.of(a[1]))).getAsJsonArray();
        long t0 = System.nanoTime(); Model raw = KeyFramesAdapter.GEO_GSON.fromJson(Files.readString(dir.resolve("karaboran.geo.json")), Model.class); BakedGeoModel model = BakedModelFactory.DEFAULT_FACTORY.constructGeoModel(GeometryTree.fromModel(raw)); long t1 = System.nanoTime();
        System.gc(); long m0 = Runtime.getRuntime().totalMemory() - Runtime.getRuntime().freeMemory();
        software.bernie.geckolib.loading.json.typeadapter.BakedAnimationsAdapter.COMPRESSION_CACHE = new java.util.concurrent.ConcurrentHashMap<>();
        BakedAnimations anims = KeyFramesAdapter.GEO_GSON.fromJson(JsonParser.parseString(Files.readString(dir.resolve("karaboran.animation.json"))).getAsJsonObject().get("animations"), BakedAnimations.class); long t2 = System.nanoTime();
        software.bernie.geckolib.loading.json.typeadapter.BakedAnimationsAdapter.COMPRESSION_CACHE = null; System.gc(); long m1 = Runtime.getRuntime().totalMemory() - Runtime.getRuntime().freeMemory();
        Map<String, GeoBone> bones = new LinkedHashMap<>(); for (GeoBone b : model.topLevelBones()) all(b, bones); Map<String, float[]> rest = new HashMap<>(); bones.forEach((k, b) -> rest.put(k, new float[]{b.getRotX(), b.getRotY(), b.getRotZ()}));
        int kf = 0, ev = 0, unknown = 0; Set<String> loops = new TreeSet<>();
        for (var e : anims.animations().entrySet()) { Animation an = e.getValue(); ev += an.keyFrames().customInstructions().length; for (BoneAnimation b : an.boneAnimations()) { if (!bones.containsKey(b.boneName())) unknown++; kf += b.rotationKeyFrames().xKeyframes().size() + b.positionKeyFrames().xKeyframes().size() + b.scaleKeyFrames().xKeyframes().size(); } loops.add(an.loopType() == Animation.LoopType.LOOP ? "loop" : an.loopType() == Animation.LoopType.HOLD_ON_LAST_FRAME ? "hold" : "once"); }
        int[] n = new int[1];
        try (DataOutputStream out = new DataOutputStream(new BufferedOutputStream(new FileOutputStream(a[2])))) {
            for (JsonElement j : jobs) { JsonObject o = j.getAsJsonObject(); bones.forEach((k, b) -> { float[] r = rest.get(k); b.updateRotation(r[0], r[1], r[2]); b.updatePosition(0, 0, 0); b.updateScale(1, 1, 1); });
                if (!o.get("anim").isJsonNull()) { double tick = o.get("t").getAsDouble() * 20; Animation an = anims.animations().get(o.get("anim").getAsString());
                    for (BoneAnimation b : an.boneAnimations()) { GeoBone g = bones.get(b.boneName()); float[] r = rest.get(b.boneName()); var R = b.rotationKeyFrames(); var P = b.positionKeyFrames(); var Z = b.scaleKeyFrames();
                        if (!R.xKeyframes().isEmpty()) g.updateRotation((float) at(R.xKeyframes(), tick) + r[0], (float) at(R.yKeyframes(), tick) + r[1], (float) at(R.zKeyframes(), tick) + r[2]);
                        if (!P.xKeyframes().isEmpty()) g.updatePosition((float) at(P.xKeyframes(), tick), (float) at(P.yKeyframes(), tick), (float) at(P.zKeyframes(), tick));
                        if (!Z.xKeyframes().isEmpty()) g.updateScale((float) at(Z.xKeyframes(), tick), (float) at(Z.yKeyframes(), tick), (float) at(Z.zKeyframes(), tick)); } }
                n[0] = 0; PoseStack ps = new PoseStack(); Map<String, byte[]> sink = new HashMap<>(); for (GeoBone b : model.topLevelBones()) walk(b, ps, sink, n);
                for (var rb : raw.minecraftGeometry()[0].bones()) out.write(sink.get(rb.name())); }
        }
        System.out.printf(Locale.ROOT, "GeckoLib loaded: format %s, %d bones, %d quads, %d animations %s, %d keyframes, %d timeline events, %d unknown bones | geo %.0f ms, animations %.0f ms, about %.1f MB in memory%n", raw.formatVersion(), bones.size(), n[0], anims.animations().size(), loops, kf, ev, unknown, (t1 - t0) / 1e6, (t2 - t1) / 1e6, (m1 - m0) / 1048576.0);
    }
}

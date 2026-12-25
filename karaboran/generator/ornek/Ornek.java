package ornek;

import com.mojang.blaze3d.vertex.PoseStack;
import com.mojang.blaze3d.vertex.VertexConsumer;
import java.util.function.ToDoubleFunction;
import java.util.regex.*;
import net.minecraft.client.renderer.*;
import net.minecraft.client.renderer.entity.EntityRendererProvider;
import net.minecraft.client.renderer.texture.OverlayTexture;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.util.Mth;
import net.minecraft.world.entity.*;
import net.minecraft.world.entity.monster.Monster;
import net.minecraft.world.level.Level;
import software.bernie.geckolib.animatable.GeoEntity;
import software.bernie.geckolib.animatable.instance.*;
import software.bernie.geckolib.animation.*;
import software.bernie.geckolib.animation.AnimationState;   // Minecraft'ın aynı adlı sınıfıyla karışmasın
import software.bernie.geckolib.cache.object.*;
import software.bernie.geckolib.model.DefaultedEntityGeoModel;
import software.bernie.geckolib.renderer.*;
import software.bernie.geckolib.renderer.layer.GeoRenderLayer;
import software.bernie.geckolib.util.GeckoLibUtil;

public class Ornek {
    static final String MODID = "modid";
    static final String[] HEADS = {"Center", "Left", "Right"};

    // [1] MODEL + bakış yönünü 12 boyun kemiğine dağıtma
    public static class KaraboranModel extends DefaultedEntityGeoModel<Karaboran> {
        public KaraboranModel() { super(ResourceLocation.fromNamespaceAndPath(MODID, "karaboran")); }

        @Override public void setCustomAnimations(Karaboran e, long id, AnimationState<Karaboran> s) {
            super.setCustomAnimations(e, id, s);
            aim("Center", e.lookYaw[0], e.lookPitch[0]);
            aim("Left", e.lookYaw[1], e.lookPitch[1]);
            aim("Right", e.lookYaw[2], e.lookPitch[2]);
        }
        // derece cinsinden: yaw + = sola, pitch + = yukarı. Güvenli sınır: yaw ±45, pitch ±35
        private void aim(String side, float yaw, float pitch) {
            for (int i = 1; i <= 12; i++) {
                GeoBone b = getAnimationProcessor().getBone(String.format("%s_Neck_%02d", side, i));
                if (b == null) continue;
                float w = i / 78f;                       // 1+2+...+12 = 78, uca doğru artan pay
                b.setRotY(b.getRotY() + yaw * w * Mth.DEG_TO_RAD);
                b.setRotX(b.getRotX() + pitch * w * Mth.DEG_TO_RAD);
            }
        }
    }

    // [2] RENDERER: ölçek + üç parlama katmanı
    public static class KaraboranRenderer extends GeoEntityRenderer<Karaboran> {
        public KaraboranRenderer(EntityRendererProvider.Context c) {
            super(c, new KaraboranModel());
            withScale(1.0f);                             // 1.0 = 35 blok, 0.5 = 17,5 blok
            addRenderLayer(new Glow(this, "karaboran_emissive", e -> e.glowNormal));
            addRenderLayer(new ChargeGlow(this));
            addRenderLayer(new Glow(this, "karaboran_wing_emissive", e -> e.glowWing));
        }
    }
    public static class Glow extends GeoRenderLayer<Karaboran> {
        private final ResourceLocation tex; private final ToDoubleFunction<Karaboran> power;
        public Glow(GeoRenderer<Karaboran> r, String name, ToDoubleFunction<Karaboran> power) {
            super(r); this.power = power;
            this.tex = ResourceLocation.fromNamespaceAndPath(MODID, "textures/entity/" + name + ".png");
        }
        @Override public void render(PoseStack ps, Karaboran e, BakedGeoModel m, RenderType rt, MultiBufferSource buf, VertexConsumer vc, float pt, int light, int overlay) {
            int a = (int) (Mth.clamp(power.applyAsDouble(e), 0, 1) * 255);
            if (a < 4) return;                           // kapalı katman hiç çizilmez
            RenderType t = RenderType.entityTranslucentEmissive(tex);
            getRenderer().reRender(m, ps, buf, e, t, buf.getBuffer(t), pt, LightTexture.FULL_BRIGHT, OverlayTexture.NO_OVERLAY, a << 24 | 0xFFFFFF);
        }
    }

    // Enerji haritası kemik kemik çizilir; böylece tek kafa enerji toplarken yalnızca o boyun parlar
    public static class ChargeGlow extends GeoRenderLayer<Karaboran> {
        private static final ResourceLocation TEX = ResourceLocation.fromNamespaceAndPath(MODID, "textures/entity/karaboran_charge_emissive.png");
        public ChargeGlow(GeoRenderer<Karaboran> r) { super(r); }
        @Override public void renderForBone(PoseStack ps, Karaboran e, GeoBone b, RenderType rt, MultiBufferSource buf, VertexConsumer vc, float pt, int light, int overlay) {
            if (b.getCubes().isEmpty()) return;
            String n = b.getName();
            float g = e.glowCharge;                      // bütün vücut
            for (int i = 0; i < 3; i++) if (n.matches(HEADS[i] + "_(Neck|Head|Jaw).*")) g = Math.max(g, e.glowHead[i]);
            if (g < 0.02f) return;
            RenderType t = RenderType.entityTranslucentEmissive(TEX);
            getRenderer().renderCubesOfBone(ps, b, buf.getBuffer(t), LightTexture.FULL_BRIGHT, OverlayTexture.NO_OVERLAY, (int) (Math.min(g, 1) * 255) << 24 | 0xFFFFFF);
        }
    }

    // [3] VARLIK: gövde + bağımsız üç kafa denetleyicisi ve zaman işaretleri
    public static class Karaboran extends Monster implements GeoEntity {
        public float glowNormal = 1, glowCharge = 0, glowWing = 0;
        public final float[] glowHead = new float[3];       // orta, sol, sağ
        public final float[] lookYaw = new float[3], lookPitch = new float[3];
        private final AnimatableInstanceCache cache = GeckoLibUtil.createInstanceCache(this);
        public Karaboran(EntityType<? extends Monster> t, Level l) { super(t, l); }
        static RawAnimation loop(String n) { return RawAnimation.begin().thenLoop("animation.karaboran." + n); }
        static RawAnimation once(String n) { return RawAnimation.begin().thenPlay("animation.karaboran." + n); }

        @Override public void registerControllers(AnimatableManager.ControllerRegistrar c) {
            c.add(new AnimationController<>(this, "govde", 8, s -> s.setAndContinue(loop(s.isMoving() ? "walk" : "idle")))
                .triggerableAnim("ultimate", once("ultimate_heart_of_the_storm"))
                .setCustomInstructionKeyframeHandler(e -> events(e.getKeyframeData().getInstructions())));
            for (String h : new String[] {"center", "left", "right"}) {   // sonra eklenen denetleyici o kafanın kemiklerini devralır
                AnimationController<Karaboran> k = new AnimationController<>(this, h, 5, st -> PlayState.STOP);
                for (String x : new String[] {"", "_air"}) {              // yerde/hover'da "", flight ve glide'da "_air"
                    String p = "animation.karaboran.storm_beam_" + h;
                    // charge ve open "son karede kalır" türündedir; zincirin ilerlemesi için PLAY_ONCE ile çağrılmalı
                    k.triggerableAnim("beam" + x, RawAnimation.begin().then(p + "_charge" + x, Animation.LoopType.PLAY_ONCE).then(p + "_open" + x, Animation.LoopType.PLAY_ONCE).thenLoop(p + "_fire" + x));
                    k.triggerableAnim("beam_end" + x, RawAnimation.begin().thenPlay(p + "_end" + x));   // ışın süresi dolunca tetikle
                    for (String a : new String[] {"bite", "roar", "turn_left", "turn_right"}) k.triggerableAnim(a + x, RawAnimation.begin().thenPlay("animation.karaboran." + h + "_" + a + x));
                    k.triggerableAnim("idle" + x, loop(h + "_idle" + x));  // turn_* sonrası başı yumuşakça geri getirir; ardından stopTriggeredAnim
                }
                c.add(k.setCustomInstructionKeyframeHandler(e -> events(e.getKeyframeData().getInstructions())));
            }
        }
        private static final Pattern CALL = Pattern.compile("(\\w+)\\(([^)]*)\\)");
        private void events(String line) {               // "camera_shake(1.8,0.9);shockwave('ground_impact_fx',18);"
            for (Matcher m = CALL.matcher(line); m.find(); ) {
                String[] a = m.group(2).replace("'", "").split(",");
                switch (m.group(1)) {
                    case "camera_shake" -> { /* a[0] = şiddet, a[1] = saniye */ }
                    case "shockwave" -> { /* a[0] = FX kemiği, a[1] = yarıçap (blok) */ }
                    case "knockback" -> { /* a[0] = FX kemiği, a[1] = yarıçap, a[2] = kuvvet */ }
                    case "glow" -> { /* a[0] = normal | charge | charge_center | charge_left | charge_right | wing, a[1] = hedef 0-1, a[2] = saniye */ }
                    default -> { }
                }
            }
        }
        @Override public AnimatableInstanceCache getAnimatableInstanceCache() { return cache; }
    }

    // [4] FX KEMİĞİNİN DÜNYA KONUMU (istemci tarafı, renderer içinde)
    static org.joml.Vector3d fx(GeoEntityRenderer<Karaboran> r, String bone) {
        GeoBone b = r.getGeoModel().getBone(bone).orElseThrow();
        b.setTrackingMatrices(true);                     // ilk karede açılır, sonraki karede konum hazırdır
        return b.getWorldPosition();
    }
}

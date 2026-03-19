import os
import json
import discord
from discord.ext import commands
import torch
import torch.distributed as dist
from model import Transformer, ModelArgs
from generate import generate
from transformers import AutoTokenizer
import asyncio
import logging

# إعداد التسجيل
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# إعدادات البوت
BOT_TOKEN = "MTQ4Mzk3NTg0OTM1MDAwODkzNA.GNquhQ.-jjAu_EUYTj9_9E1L-oQQCv2duC3jkGKROMd9k"  # ضع التوكن هنا
PREFIX = "!"
MODEL_PATH = "./"
CONFIG_PATH = "config_671B.json"
MAX_NEW_TOKENS = 200
TEMPERATURE = 0.7

world_size = 1
rank = 0

class DeepBot(commands.Bot):
    def __init__(self):
        intents = discord.Intents.default()
        intents.message_content = True
        intents.messages = True
        super().__init__(command_prefix=PREFIX, intents=intents)
        
        self.model = None
        self.tokenizer = None
        self.model_ready = False
        self.conversation_history = {}
        
    async def setup_hook(self):
        await self.load_model()
        
    async def load_model(self):
        try:
            await self.loop.run_in_executor(None, self._load_model_sync)
            logger.info("✓ تم تحميل الموديل بنجاح")
            self.model_ready = True
        except Exception as e:
            logger.error(f"✗ فشل تحميل الموديل: {e}")
            
    def _load_model_sync(self):
        torch.set_default_dtype(torch.bfloat16)
        if torch.cuda.is_available():
            torch.set_default_device("cuda")
        else:
            torch.set_default_device("cpu")
        
        with open(CONFIG_PATH, 'r') as f:
            args = ModelArgs(**json.load(f))
            
        self.model = Transformer(args)
        
        try:
            from safetensors.torch import load_model
            ckpt_path = os.path.join(MODEL_PATH, f"model{rank}-mp{world_size}.safetensors")
            if os.path.exists(ckpt_path):
                load_model(self.model, ckpt_path)
                logger.info("✓ تم تحميل الأوزان")
        except Exception as e:
            logger.warning(f"لم يتم تحميل الأوزان: {e}")
            
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
        self.model.eval()
        
    async def generate_response(self, user_id, prompt):
        if not self.model_ready:
            return "❌ الموديل قيد التحميل، انتظر قليلاً..."
            
        try:
            if user_id not in self.conversation_history:
                self.conversation_history[user_id] = []
            
            history = self.conversation_history[user_id][-5:]  آخر 5 رسائل
            messages = []
            for msg in history:
                messages.append({"role": msg["role"], "content": msg["content"]})
            messages.append({"role": "user", "content": prompt})
            
            prompt_tokens = self.tokenizer.apply_chat_template(
                messages, 
                add_generation_prompt=True
            )
            
            completion_tokens = await self.loop.run_in_executor(
                None,
                lambda: generate(
                    self.model, 
                    [prompt_tokens], 
                    MAX_NEW_TOKENS, 
                    self.tokenizer.eos_token_id, 
                    TEMPERATURE
                )
            )
            
            response = self.tokenizer.decode(
                completion_tokens[0], 
                skip_special_tokens=True
            )
            
            self.conversation_history[user_id].append({"role": "user", "content": prompt})
            self.conversation_history[user_id].append({"role": "assistant", "content": response})
            
            if len(self.conversation_history[user_id]) > 20:
                self.conversation_history[user_id] = self.conversation_history[user_id][-20:]
            
            return response
            
        except Exception as e:
            logger.error(f"خطأ: {e}")
            return f"❌ حدث خطأ: {str(e)}"

bot = DeepBot()

@bot.event
async def on_ready():
    logger.info(f"✅ {bot.user} متصل وجاهز!")
    await bot.change_presence(activity=discord.Game(name=f"{PREFIX}help"))

@bot.event
async def on_message(message):
    if message.author.bot:
        return
    await bot.process_commands(message)

@bot.command(name="ask")
async def ask(ctx, *, question):
    async with ctx.typing():
        response = await bot.generate_response(str(ctx.author.id), question)
    
    if len(response) > 1900:
        parts = [response[i:i+1900] for i in range(0, len(response), 1900)]
        for part in parts:
            await ctx.send(part)
    else:
        await ctx.send(response)

@bot.command(name="askar")
async def ask_arabic(ctx, *, question):
    """نسخة عربية من الأمر"""
    async with ctx.typing():
        response = await bot.generate_response(str(ctx.author.id), question)
    
    if len(response) > 1900:
        parts = [response[i:i+1900] for i in range(0, len(response), 1900)]
        for part in parts:
            await ctx.send(part)
    else:
        await ctx.send(response)

@bot.command(name="clear")
async def clear_history(ctx):
    if str(ctx.author.id) in bot.conversation_history:
        bot.conversation_history[str(ctx.author.id)] = []
    await ctx.send("✅ تم مسح المحادثة!")

@bot.command(name="stats")
async def show_stats(ctx):
    embed = discord.Embed(
        title="📊 DeepBot Stats",
        color=discord.Color.blue()
    )
    embed.add_field(name="الحالة", value="✅ جاهز" if bot.model_ready else "⏳ تحميل", inline=True)
    embed.add_field(name="GPU", value="✅ متوفر" if torch.cuda.is_available() else "❌ غير متوفر", inline=True)
    embed.add_field(name="المستخدمين النشطين", value=str(len(bot.conversation_history)), inline=True)
    
    if torch.cuda.is_available():
        embed.add_field(
            name="GPU Memory", 
            value=f"{torch.cuda.memory_allocated()/1e9:.1f}GB / {torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB",
            inline=False
        )
    
    await ctx.send(embed=embed)

@bot.command(name="help")
async def help_command(ctx):
    embed = discord.Embed(
        title="🤖 DeepBot Commands",
        description="بوت الذكاء الاصطناعي المتطور",
        color=discord.Color.green()
    )
    embed.add_field(name="!ask <سؤال>", value="اسأل البوت أي سؤال", inline=False)
    embed.add_field(name="!askar <سؤال>", value="نفس الأمر بالعربية", inline=False)
    embed.add_field(name="!clear", value="مسح تاريخ المحادثة", inline=False)
    embed.add_field(name="!stats", value="إحصائيات البوت", inline=False)
    embed.add_field(name="!help", value="عرض هذه المساعدة", inline=False)
    embed.set_footer(text="DeepBot v1.0")
    await ctx.send(embed=embed)

if __name__ == "__main__":
    bot.run(BOT_TOKEN)